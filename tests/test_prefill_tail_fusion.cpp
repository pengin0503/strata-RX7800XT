#include "engine/src/prefill/prefill_tail_fusion_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace tv = strata::prefill::tail_vec4;

static void require(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

static bool float_bit_eq(float a, float b) {
    std::uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

static void test_env_default_off() {
    unsetenv("STRATA_PF_TAIL_VEC4");
    require(!tv::pf_tail_vec4_enabled(), "STRATA_PF_TAIL_VEC4 must default to 0 (off)");
    setenv("STRATA_PF_TAIL_VEC4", "0", 1);
    require(!tv::pf_tail_vec4_enabled(), "STRATA_PF_TAIL_VEC4=0 must disable");
    setenv("STRATA_PF_TAIL_VEC4", "1", 1);
    require(tv::pf_tail_vec4_enabled(), "STRATA_PF_TAIL_VEC4=1 must enable");
    unsetenv("STRATA_PF_TAIL_VEC4");
    std::printf("[PASS] env default=0 and toggle\n");
}

static void test_moe_combine16_case(std::int64_t T, std::int64_t D, int top_k) {
    const int n_rows = static_cast<int>(T) * top_k;
    std::vector<std::uint16_t> dm16(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(D));
    std::vector<std::int32_t>  slot(static_cast<std::size_t>(T) * static_cast<std::size_t>(top_k));
    std::vector<float>         w(static_cast<std::size_t>(T) * static_cast<std::size_t>(top_k));
    std::vector<float>         shared(static_cast<std::size_t>(T) * static_cast<std::size_t>(D));
    std::vector<float>         sg(static_cast<std::size_t>(T));
    std::vector<float>         bo_ref(static_cast<std::size_t>(T) * static_cast<std::size_t>(D), 0.f);
    std::vector<float>         bo_vec4(static_cast<std::size_t>(T) * static_cast<std::size_t>(D), 0.f);

    std::uint32_t seed = 0x12345678u ^ static_cast<std::uint32_t>(D * 131 + top_k * 17);
    auto next_f = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (static_cast<float>(seed >> 8) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
    };

    for (auto& x : dm16) x = tv::f32_to_fp16_bits(next_f());
    for (auto& x : shared) x = next_f();
    for (auto& x : sg) x = next_f() * 2.0f;
    for (std::int64_t t = 0; t < T; ++t) {
        float wsum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            slot[t * top_k + k] = static_cast<std::int32_t>((t * 7 + k * 3) % n_rows);
            const float wk = 0.05f + std::fabs(next_f());
            w[t * top_k + k] = wk;
            wsum += wk;
        }
        for (int k = 0; k < top_k; ++k) w[t * top_k + k] /= wsum;
    }

    tv::moe_combine16_ref(dm16.data(), slot.data(), w.data(), shared.data(), sg.data(), bo_ref.data(), T, D, top_k);
    tv::moe_combine16_vec4_host(dm16.data(), slot.data(), w.data(), shared.data(), sg.data(), bo_vec4.data(), T, D, top_k);

    for (std::size_t i = 0; i < bo_ref.size(); ++i) {
        require(float_bit_eq(bo_ref[i], bo_vec4[i]), "moe_combine16_vec4 must be bit-exact FP32 vs ref");
    }
    std::printf("[PASS] moe_combine16_vec4 T=%lld D=%lld top_k=%d (bit-exact FP32)\n",
                static_cast<long long>(T), static_cast<long long>(D), top_k);
}

static void test_gdn_conv_l2_case(std::int64_t T, int n_qk_heads, int n_v_heads, bool with_hist, float eps) {
    const int head_dim = tv::kGdnHeadDim;
    const int n_heads = 2 * n_qk_heads + n_v_heads;
    const int C = n_heads * head_dim;

    std::vector<float> hist(static_cast<std::size_t>(C) * 3u);
    std::vector<float> qkv(static_cast<std::size_t>(T) * static_cast<std::size_t>(C));
    std::vector<float> conv_w(static_cast<std::size_t>(C) * 4u);
    std::vector<std::uint16_t> h16_ref(static_cast<std::size_t>(T) * static_cast<std::size_t>(C), 0);
    std::vector<std::uint16_t> h16_vec4(static_cast<std::size_t>(T) * static_cast<std::size_t>(C), 0);

    std::uint32_t seed = 0xCAFEBABEu ^ static_cast<std::uint32_t>(T * 31 + (with_hist ? 7 : 0));
    auto next_f = [&]() -> float {
        seed = seed * 1664525u + 1013904223u;
        return (static_cast<float>(seed >> 8) / static_cast<float>(1u << 24)) * 2.0f - 1.0f;
    };

    for (auto& x : hist) x = next_f();
    for (auto& x : qkv) x = next_f();
    for (auto& x : conv_w) x = next_f() * 0.5f;

    const float* hist_ptr = with_hist ? hist.data() : nullptr;
    tv::gdn_conv_l2_h16_ref(hist_ptr, qkv.data(), conv_w.data(), h16_ref.data(), T, C, n_qk_heads, head_dim, eps);
    tv::gdn_conv_l2_h16_vec4_host(hist_ptr, qkv.data(), conv_w.data(), h16_vec4.data(), T, C, n_qk_heads, head_dim, eps);

    float max_abs = 0.0f;
    std::size_t fp16_diff_count = 0;
    std::uint16_t max_ulp = 0;
    for (std::size_t i = 0; i < h16_ref.size(); ++i) {
        if (h16_ref[i] != h16_vec4[i]) {
            ++fp16_diff_count;
            const std::uint16_t ulp = h16_ref[i] > h16_vec4[i]
                ? static_cast<std::uint16_t>(h16_ref[i] - h16_vec4[i])
                : static_cast<std::uint16_t>(h16_vec4[i] - h16_ref[i]);
            if (ulp > max_ulp) max_ulp = ulp;
        }
        const float d = std::fabs(tv::fp16_bits_to_f32(h16_ref[i]) - tv::fp16_bits_to_f32(h16_vec4[i]));
        if (d > max_abs) max_abs = d;
    }
    require(max_ulp <= 1, "gdn_conv_l2_h16_vec4 FP16 max ULP must be <= 1");
    require(max_abs <= 1e-3f, "gdn_conv_l2_h16_vec4 FP32 diff must be bounded");
    std::printf("[PASS] gdn_conv_l2_h16_vec4 T=%lld C=%d qk=%d v=%d hist=%d eps=%.1e (max_abs=%.3e, fp16_diff=%zu/%zu, max_ulp=%u)\n",
                static_cast<long long>(T), C, n_qk_heads, n_v_heads, with_hist ? 1 : 0, eps,
                max_abs, fp16_diff_count, h16_ref.size(), static_cast<unsigned>(max_ulp));
}

int main() {
    static_assert(tv::kMaxScratchBytes == 0, "SCR must be 0 B");
    static_assert(tv::kMoeCombineLdsBytes == 0, "moe_combine16_vec4 LDS must be 0 B");
    static_assert(tv::kConvWidth == 4, "conv kernel width must be 4");

    test_env_default_off();

    // Aligned D=2048 and odd tail D=2053, top-k=8 and top-k=10
    test_moe_combine16_case(4, 2048, 8);
    test_moe_combine16_case(4, 2048, 10);
    test_moe_combine16_case(4, 2053, 8);
    test_moe_combine16_case(4, 2053, 10);

    // GDN causal depthwise conv1d (width 4) + L2 norm eps, with & without history, multi-tile T=130
    test_gdn_conv_l2_case(130, 2, 2, true,  1e-6f);
    test_gdn_conv_l2_case(130, 2, 2, false, 1e-6f);
    test_gdn_conv_l2_case(65,  4, 4, true,  1e-12f);

    std::printf("ALL TESTS PASSED\n");
    return 0;
}
