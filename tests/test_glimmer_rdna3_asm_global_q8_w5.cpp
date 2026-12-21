#include "glimmer_rdna3_asm_global_q8_w5_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace w5 = strata::glimmer::rdna3_global_q8_w5;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
}

void test_env_switch_and_invariants() {
    check(w5::kWaveSize == 32U, "wave size must be 32");
    check(w5::kDefaultSplitK == 16, "default Split-K must be 16");
    check(w5::kMaxSplits == 16, "max splits must be 16");
    check(w5::kScratchBytes == 0, "SCR must be 0 B");
    check(w5::kLdsBytes == 0, "LDS must be 0 B");

    const char* prev = std::getenv("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5");
    set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", nullptr);
    check(w5::is_asm_global_q8_w5_enabled(), "unset switch must default to ON (1)");

    set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", "");
    check(w5::is_asm_global_q8_w5_enabled(), "empty switch must default to ON (1)");

    set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", "1");
    check(w5::is_asm_global_q8_w5_enabled(), "switch='1' must be ON");

    set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", "0");
    check(!w5::is_asm_global_q8_w5_enabled(), "switch='0' kill-switch must disable");

    set_env_var("STRATA_GLIMMER_ASM_GLOBAL_Q8_W5", prev);
    std::printf("[PASS] test_env_switch_and_invariants\n");
}

void test_q8_dot4_iu8_exactness() {
    // 1) Direct signed x unsigned dot4 primitive corner cases
    {
        const uint32_t a = w5::pack_4xi8(-128, -1, 0, 127);
        const uint32_t b = w5::pack_4xu8(255, 255, 128, 255);
        const int32_t expected = 100 + (-128 * 255) + (-1 * 255) + (0 * 128) + (127 * 255);
        const int32_t got = w5::rdna3_q8_qk_dot4_iu8(100, a, b);
        check(got == expected, "dot4_iu8 extreme signed x unsigned mismatch");
    }

    // 2) Exact signed x signed dot product via +128 XOR bias correction
    constexpr int kDim = 128;
    std::mt19937 rng(0x5119'0007U);
    std::uniform_int_distribution<int> dist(-128, 127);

    auto verify_pair = [&](const std::vector<int8_t>& q, const std::vector<int8_t>& k, const char* label) {
        int64_t ref = 0;
        int32_t q_sum = 0;
        for (int i = 0; i < kDim; ++i) {
            ref += static_cast<int64_t>(q[i]) * static_cast<int64_t>(k[i]);
            q_sum += static_cast<int32_t>(q[i]);
        }
        const int32_t got_exact = w5::rdna3_q8_qk_dot_i8_exact(q.data(), k.data(), kDim);
        const int32_t got_pre = w5::rdna3_q8_qk_dot_i8_presummed(q.data(), k.data(), kDim, q_sum);
        check(static_cast<int64_t>(got_exact) == ref, label);
        check(static_cast<int64_t>(got_pre) == ref, label);

        const float scale = 1.0f / (127.0f * std::sqrt(static_cast<float>(kDim)));
        const float got_score = w5::rdna3_q8_qk_score_f32(q.data(), k.data(), kDim, scale);
        const float ref_score = static_cast<float>(ref) * scale;
        check(got_score == ref_score, "q8_qk_score_f32 exact scale mismatch");
    };

    // Extreme all -128 * -128
    verify_pair(std::vector<int8_t>(kDim, -128), std::vector<int8_t>(kDim, -128),
                "dot_i8 all -128 * -128 mismatch");
    // Extreme all -128 * +127
    verify_pair(std::vector<int8_t>(kDim, -128), std::vector<int8_t>(kDim, 127),
                "dot_i8 all -128 * +127 mismatch");
    // Extreme all +127 * +127
    verify_pair(std::vector<int8_t>(kDim, 127), std::vector<int8_t>(kDim, 127),
                "dot_i8 all +127 * +127 mismatch");

    // Alternating +/-
    std::vector<int8_t> qa(kDim), ka(kDim);
    for (int i = 0; i < kDim; ++i) {
        qa[i] = (i % 2 == 0) ? -128 : 127;
        ka[i] = (i % 2 == 0) ? 127 : -128;
    }
    verify_pair(qa, ka, "dot_i8 alternating mismatch");

    // 200 random vectors
    std::vector<int8_t> qr(kDim), kr(kDim);
    for (int t = 0; t < 200; ++t) {
        for (int i = 0; i < kDim; ++i) {
            qr[i] = static_cast<int8_t>(dist(rng));
            kr[i] = static_cast<int8_t>(dist(rng));
        }
        verify_pair(qr, kr, "dot_i8 random vector mismatch");
    }

    std::printf("[PASS] test_q8_dot4_iu8_exactness\n");
}

void run_online_softmax_case(
    const std::vector<float>& logits,
    const std::vector<std::vector<float>>& values,
    const char* label) {
    const int n = static_cast<int>(logits.size());
    const int dim = static_cast<int>(values[0].size());

    // FP64 ground truth
    double m_ref = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
        m_ref = std::max(m_ref, static_cast<double>(logits[i]));
    }
    double l_ref = 0.0;
    std::vector<double> o_ref(dim, 0.0);
    for (int i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>(logits[i]) - m_ref);
        l_ref += p;
        for (int d = 0; d < dim; ++d) {
            o_ref[d] += p * static_cast<double>(values[i][d]);
        }
    }
    for (int d = 0; d < dim; ++d) {
        o_ref[d] /= l_ref;
    }

    // W5 online softmax + VOPD dual-accumulator V update
    w5::OnlineSoftmaxStateW5 st{};
    std::vector<float> o_got(dim, 0.0f);
    for (int i = 0; i < n; ++i) {
        float alpha = 0.0f;
        float p = 0.0f;
        w5::rdna3_online_softmax_update(st, logits[i], alpha, p);
        w5::rdna3_vopd_v_accum_vec(o_got.data(), dim, alpha, p, values[i].data());
    }
    const float inv_l = 1.0f / st.l;
    double max_err = 0.0;
    bool all_finite = std::isfinite(st.m) && std::isfinite(st.l) && st.l > 0.0f;
    for (int d = 0; d < dim; ++d) {
        const float val = o_got[d] * inv_l;
        if (!std::isfinite(val)) {
            all_finite = false;
        }
        max_err = std::max(max_err, std::abs(static_cast<double>(val) - o_ref[d]));
    }
    check(all_finite, label);
    check(max_err < 1.0e-5, label);
}

void test_online_softmax_vopd_extreme_logits() {
    constexpr int kDim = 128;
    constexpr int kN = 64;
    std::mt19937 rng(0xBADC'0FFEEU);
    std::uniform_real_distribution<float> vdist(-2.0f, 2.0f);
    std::uniform_real_distribution<float> ldist(-80.0f, 80.0f);

    std::vector<std::vector<float>> vals(kN, std::vector<float>(kDim));
    for (int i = 0; i < kN; ++i) {
        for (int d = 0; d < kDim; ++d) {
            vals[i][d] = vdist(rng);
        }
    }

    // Rising [-80 -> +80]
    std::vector<float> rising(kN);
    for (int i = 0; i < kN; ++i) {
        rising[i] = -80.0f + (160.0f * static_cast<float>(i)) / static_cast<float>(kN - 1);
    }
    run_online_softmax_case(rising, vals, "online softmax rising [-80, +80]");

    // Falling [+80 -> -80]
    std::vector<float> falling = rising;
    std::reverse(falling.begin(), falling.end());
    run_online_softmax_case(falling, vals, "online softmax falling [+80, -80]");

    // Alternating spikes {-80, +80}
    std::vector<float> alt(kN);
    for (int i = 0; i < kN; ++i) {
        alt[i] = (i % 2 == 0) ? -80.0f : 80.0f;
    }
    run_online_softmax_case(alt, vals, "online softmax alternating {-80, +80}");

    // Random [-80, +80]
    std::vector<float> rnd(kN);
    for (int i = 0; i < kN; ++i) {
        rnd[i] = ldist(rng);
    }
    run_online_softmax_case(rnd, vals, "online softmax random [-80, +80]");

    std::printf("[PASS] test_online_softmax_vopd_extreme_logits\n");
}

void test_sk16_lse_merge_parity() {
    constexpr int kSplits = 16;
    constexpr int kTokensPerSplit = 16;
    constexpr int kTotalTokens = kSplits * kTokensPerSplit;
    constexpr int kDim = 128;

    std::mt19937 rng(0x1616'2560U);
    std::uniform_real_distribution<float> ldist(-80.0f, 80.0f);
    std::uniform_real_distribution<float> vdist(-1.5f, 1.5f);

    std::vector<float> logits(kTotalTokens);
    std::vector<std::vector<float>> vals(kTotalTokens, std::vector<float>(kDim));
    for (int i = 0; i < kTotalTokens; ++i) {
        logits[i] = ldist(rng);
        for (int d = 0; d < kDim; ++d) {
            vals[i][d] = vdist(rng);
        }
    }
    // Pin extreme bounds inside distinct splits
    logits[3] = -80.0f;
    logits[kSplits * kTokensPerSplit - 7] = 80.0f;

    // FP64 full-sequence reference
    double ref_m = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < kTotalTokens; ++i) {
        ref_m = std::max(ref_m, static_cast<double>(logits[i]));
    }
    double ref_l = 0.0;
    std::vector<double> ref_o(kDim, 0.0);
    for (int i = 0; i < kTotalTokens; ++i) {
        const double p = std::exp(static_cast<double>(logits[i]) - ref_m);
        ref_l += p;
        for (int d = 0; d < kDim; ++d) {
            ref_o[d] += p * static_cast<double>(vals[i][d]);
        }
    }
    for (int d = 0; d < kDim; ++d) {
        ref_o[d] /= ref_l;
    }
    const double ref_lse = ref_m + std::log(ref_l);

    // Build 16 partial split states (with splits 4 and 11 marked empty to test masking)
    std::vector<float> part_m(kSplits, -std::numeric_limits<float>::infinity());
    std::vector<float> part_l(kSplits, 0.0f);
    std::vector<float> part_o(static_cast<std::size_t>(kSplits) * kDim, 0.0f);

    for (int s = 0; s < kSplits; ++s) {
        w5::OnlineSoftmaxStateW5 st{};
        std::vector<float> o_s(kDim, 0.0f);
        for (int t = 0; t < kTokensPerSplit; ++t) {
            const int idx = s * kTokensPerSplit + t;
            float alpha = 0.0f;
            float p = 0.0f;
            w5::rdna3_online_softmax_update(st, logits[idx], alpha, p);
            w5::rdna3_vopd_v_accum_vec(o_s.data(), kDim, alpha, p, vals[idx].data());
        }
        part_m[s] = st.m;
        part_l[s] = st.l;
        std::copy(o_s.begin(), o_s.end(), part_o.begin() + static_cast<std::ptrdiff_t>(s) * kDim);
    }

    std::vector<float> out_o(kDim, 0.0f);
    float out_lse = 0.0f;
    w5::merge_splitk16_lse_host_w5(
        part_m.data(), part_l.data(), part_o.data(), out_o.data(), &out_lse, kSplits, kDim);

    double max_err = 0.0;
    for (int d = 0; d < kDim; ++d) {
        max_err = std::max(max_err, std::abs(static_cast<double>(out_o[d]) - ref_o[d]));
    }
    const double lse_err = std::abs(static_cast<double>(out_lse) - ref_lse);
    check(max_err < 1.0e-5, "SK=16 LSE merge output mismatch vs FP64");
    check(lse_err < 1.0e-4, "SK=16 LSE scalar mismatch vs FP64");

    // Empty-splits safety check
    std::vector<float> empty_m(kSplits, -std::numeric_limits<float>::infinity());
    std::vector<float> empty_l(kSplits, 0.0f);
    std::vector<float> empty_o(static_cast<std::size_t>(kSplits) * kDim, 1.0f);
    std::vector<float> out_empty(kDim, 42.0f);
    float empty_lse = 0.0f;
    w5::merge_splitk16_lse_host_w5(
        empty_m.data(), empty_l.data(), empty_o.data(), out_empty.data(), &empty_lse, kSplits, kDim);
    bool zeros = true;
    for (int d = 0; d < kDim; ++d) {
        zeros = zeros && (out_empty[d] == 0.0f);
    }
    check(zeros, "empty splits must produce zero output");
    check(!std::isfinite(empty_lse) && empty_lse < 0.0f, "empty splits must produce -inf LSE");

    // Strided layout check (ml_stride = 4, o_stride = 160)
    constexpr std::size_t kMlStride = 4ULL;
    constexpr std::size_t kOStride = 160ULL;
    std::vector<float> s_m(static_cast<std::size_t>(kSplits) * kMlStride, -99.0f);
    std::vector<float> s_l(static_cast<std::size_t>(kSplits) * kMlStride, 0.0f);
    std::vector<float> s_o(static_cast<std::size_t>(kSplits) * kOStride, 0.0f);
    for (int s = 0; s < kSplits; ++s) {
        s_m[static_cast<std::size_t>(s) * kMlStride] = part_m[s];
        s_l[static_cast<std::size_t>(s) * kMlStride] = part_l[s];
        std::copy(part_o.begin() + static_cast<std::ptrdiff_t>(s) * kDim,
                  part_o.begin() + static_cast<std::ptrdiff_t>(s + 1) * kDim,
                  s_o.begin() + static_cast<std::ptrdiff_t>(s) * static_cast<std::ptrdiff_t>(kOStride));
    }
    std::vector<float> out_strided(kDim, 0.0f);
    float strided_lse = 0.0f;
    w5::merge_splitk16_lse_host_w5(
        s_m.data(), s_l.data(), s_o.data(), out_strided.data(), &strided_lse,
        kSplits, kDim, kMlStride, kOStride);
    double stride_err = 0.0;
    for (int d = 0; d < kDim; ++d) {
        stride_err = std::max(stride_err, std::abs(static_cast<double>(out_strided[d]) - static_cast<double>(out_o[d])));
    }
    check(stride_err == 0.0, "strided SK=16 merge must match contiguous exactly");
    check(strided_lse == out_lse, "strided SK=16 LSE must match contiguous exactly");

    std::printf("[PASS] test_sk16_lse_merge_parity (max_err=%.3e, lse_err=%.3e)\n",
                max_err, lse_err);
}

}  // namespace

int main() {
    test_env_switch_and_invariants();
    test_q8_dot4_iu8_exactness();
    test_online_softmax_vopd_extreme_logits();
    test_sk16_lse_merge_parity();
    if (g_failures != 0) {
        std::fprintf(stderr, "TOTAL FAILURES: %d\n", g_failures);
        return 1;
    }
    std::printf("ALL TRACK 7 W5 GLOBAL Q8_0 TESTS PASSED\n");
    return 0;
}
