// Host unit test for Track 3 (Session 11 Part 18 — 10-Parallel Wave 4)
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Iengine/src/prefill tests/test_swift_pf_gdn_kvq_w4.cpp -o /tmp/test_w4_t3 && /tmp/test_w4_t3 && rm -f /tmp/test_w4_t3

#include "swift_pf_gdn_kvq_w4_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

using namespace strata::prefill::gdn_kvq_w4;

namespace {

int32_t fp32_ulp_diff(float a, float b) noexcept {
    if (a == b) return 0;
    int32_t ia = 0, ib = 0;
    std::memcpy(&ia, &a, sizeof(ia));
    std::memcpy(&ib, &b, sizeof(ib));
    if (ia < 0) ia = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ia));
    if (ib < 0) ib = static_cast<int32_t>(0x80000000u - static_cast<uint32_t>(ib));
    return std::abs(ia - ib);
}

void test_env_flag_default_and_parser() {
    unsetenv("STRATA_PF_GDN_KVQ_W4");
    assert(!gdn_kvq_w4_env_enabled());
    assert(!parse_gdn_kvq_w4_env(nullptr));
    assert(!parse_gdn_kvq_w4_env(""));
    assert(!parse_gdn_kvq_w4_env("0"));
    assert(!parse_gdn_kvq_w4_env("2"));
    assert(!parse_gdn_kvq_w4_env("true"));
    assert(!parse_gdn_kvq_w4_env("10"));
    assert(parse_gdn_kvq_w4_env("1"));
    std::printf("[PASS] STRATA_PF_GDN_KVQ_W4 default=0 & strict parser\n");
}

void test_hardware_invariants_and_xor_swizzle() {
    GdnPrefixMetadata meta{};
    assert(meta.chunk_tokens == 64);
    assert(meta.wave_size == 32);
    assert(meta.extra_lds_bytes == 0);
    assert(meta.scratch_bytes == 0);
    assert(meta.uses_fp32_acc);
    assert(meta.nan_inf_guard);
    assert(kGfx1101LdsMaxBytes == 65536);
    assert(sizeof(Q8_0Block) == 34);
    assert(sizeof(Float4) == 16 && alignof(Float4) == 16);

    // Bijective & self-inverse XOR swizzle over 64-col rows
    for (int r = 0; r < 64; ++r) {
        bool seen[64] = {};
        for (int c = 0; c < 64; ++c) {
            const int sc = gdn_xor_swizzle_col(r, c);
            assert(sc >= 0 && sc < 64);
            assert(!seen[sc]);
            seen[sc] = true;
            assert(gdn_xor_swizzle_col(r, sc) == c);
        }
    }
    std::printf("[PASS] Hardware invariants (0 B extra LDS, SCR=0 B, Q8_0=34 B, XOR swizzle)\n");
}

void test_gdn_prefix_dyadic_bit_exact() {
    float g[kGdnChunkTokens];
    for (int t = 0; t < kGdnChunkTokens; ++t) {
        g[t] = -0.25f * static_cast<float>((t % 4) + 1);  // exact dyadic binary floats
    }
    float out_w4[kGdnChunkTokens] = {};
    float out_ref[kGdnChunkTokens] = {};
    int clamped = -1;
    gdn_chunk_prefix_w4(g, out_w4, kGdnChunkTokens, &clamped);
    gdn_chunk_prefix_sequential_ref(g, out_ref, kGdnChunkTokens);
    assert(clamped == 0);
    for (int t = 0; t < kGdnChunkTokens; ++t) {
        assert(fp32_ulp_diff(out_w4[t], out_ref[t]) == 0);
    }
    std::printf("[PASS] GDN 64-token prefix-decay bit-exact (0 ULP) on dyadic inputs\n");
}

void test_gdn_prefix_and_recurrence_random_and_tails() {
    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist_g(-0.15f, -0.001f);
    std::uniform_real_distribution<float> dist_kv(-1.0f, 1.0f);

    const int lengths[] = {1, 17, 31, 32, 33, 63, 64};
    int32_t max_prefix_ulp = 0;
    float max_rec_abs_err = 0.0f;

    for (int len : lengths) {
        std::vector<float> g(len), k(len), v(len);
        for (int t = 0; t < len; ++t) {
            g[t] = dist_g(rng);
            k[t] = dist_kv(rng);
            v[t] = dist_kv(rng);
        }
        const float h_init = 0.375f;

        std::vector<float> p_w4(len), p_ref(len), h_w4(len), h_ref(len);
        int clamped = 0;
        gdn_chunk_prefix_w4(g.data(), p_w4.data(), len, &clamped);
        gdn_chunk_prefix_sequential_ref(g.data(), p_ref.data(), len);
        assert(clamped == 0);

        for (int t = 0; t < len; ++t) {
            const int32_t ulp = fp32_ulp_diff(p_w4[t], p_ref[t]);
            if (ulp > max_prefix_ulp) max_prefix_ulp = ulp;
            assert(ulp <= 8);
        }

        // Compare closed-form chunked decay recurrence vs sequential loop
        gdn_chunk_decay_recurrence_w4(
            g.data(), k.data(), v.data(), h_init,
            h_w4.data(), nullptr, len, &clamped);
        assert(clamped == 0);

        float h_seq = h_init;
        for (int t = 0; t < len; ++t) {
            h_seq = std::exp(g[t]) * h_seq + k[t] * v[t];
            h_ref[t] = h_seq;
            const float err = std::fabs(h_w4[t] - h_ref[t]);
            if (err > max_rec_abs_err) max_rec_abs_err = err;
            assert(err < 1e-5f);
        }
    }
    std::printf("[PASS] GDN prefix & recurrence parity (max_prefix_ulp=%d, max_rec_abs_err=%.2e)\n",
                max_prefix_ulp, static_cast<double>(max_rec_abs_err));
}

void test_gdn_nan_inf_subnormal_guard() {
    float g[kGdnChunkTokens] = {};
    float k[kGdnChunkTokens] = {};
    float v[kGdnChunkTokens] = {};
    for (int t = 0; t < kGdnChunkTokens; ++t) {
        g[t] = -0.05f;
        k[t] = 0.2f;
        v[t] = -0.3f;
    }
    g[5]  = std::numeric_limits<float>::quiet_NaN();
    g[19] = std::numeric_limits<float>::infinity();
    g[32] = -std::numeric_limits<float>::infinity();
    g[40] = 1.0e-42f;  // subnormal
    k[10] = std::numeric_limits<float>::quiet_NaN();
    v[50] = std::numeric_limits<float>::infinity();

    float p_out[kGdnChunkTokens] = {};
    float h_out[kGdnChunkTokens] = {};
    int clamped = 0;
    gdn_chunk_decay_recurrence_w4(g, k, v, 0.5f, h_out, p_out, kGdnChunkTokens, &clamped);
    assert(clamped >= 6);
    for (int t = 0; t < kGdnChunkTokens; ++t) {
        assert(std::isfinite(p_out[t]));
        assert(std::isfinite(h_out[t]));
    }
    assert(gdn_safe_exp(std::numeric_limits<float>::quiet_NaN()) == 0.0f);
    assert(gdn_safe_exp(std::numeric_limits<float>::infinity()) == 0.0f);
    assert(gdn_safe_exp(-1000.0f) == std::exp(kSafeExpMin));
    assert(gdn_safe_exp(1000.0f) == std::exp(kSafeExpMax));
    std::printf("[PASS] GDN NaN/Inf/subnormal guard clamping (clamped=%d, all outputs finite)\n", clamped);
}

void test_fused_qknorm_rope_kvq8_parity() {
    std::mt19937 rng(424242u);
    std::normal_distribution<float> dist(0.0f, 0.75f);
    std::uniform_real_distribution<float> wdist(0.5f, 1.5f);

    const int n_tokens   = 7;
    const int n_q_heads  = 8;
    const int n_kv_heads = 2;
    const int head_dim   = 128;
    const int pos_offset = 1024;
    const float eps      = 1e-6f;
    const float theta    = 10000.0f;
    const int blocks_ph  = head_dim / kQ8BlockElems;
    const int vec4_ph    = head_dim / 4;

    std::vector<float> q_in(n_tokens * n_q_heads * head_dim);
    std::vector<float> k_in(n_tokens * n_kv_heads * head_dim);
    std::vector<float> v_in(n_tokens * n_kv_heads * head_dim);
    std::vector<float> q_w(head_dim), k_w(head_dim);
    for (float& x : q_in) x = dist(rng);
    for (float& x : k_in) x = dist(rng);
    for (float& x : v_in) x = dist(rng);
    for (float& x : q_w)  x = wdist(rng);
    for (float& x : k_w)  x = wdist(rng);

    // Run fused single-pass kernel
    std::vector<Float4> q_fused(n_tokens * n_q_heads * vec4_ph);
    std::vector<Q8_0Block> k_fused(n_tokens * n_kv_heads * blocks_ph);
    std::vector<Q8_0Block> v_fused(n_tokens * n_kv_heads * blocks_ph);
    int clamped = 0;
    std::size_t vec4_stores = 0;
    const bool ok = fused_qknorm_rope_kvq8_w4(
        q_in.data(), k_in.data(), v_in.data(),
        q_w.data(), k_w.data(),
        q_fused.data(), k_fused.data(), v_fused.data(),
        n_tokens, n_q_heads, n_kv_heads, head_dim, pos_offset, eps, theta,
        &clamped, &vec4_stores);
    assert(ok);
    assert(clamped == 0);
    assert(vec4_stores == static_cast<std::size_t>(n_tokens * n_q_heads * vec4_ph));

    // Unfused 3-pass reference:
    //   Pass 1: RMSNorm (Q, K)
    //   Pass 2: RoPE (Q, K)
    //   Pass 3: Q8_0 quant (K, V)
    std::vector<float> q_ref = q_in;
    std::vector<float> k_ref = k_in;
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_q_heads; ++h) {
            apply_rmsnorm_inplace(&q_ref[(t * n_q_heads + h) * head_dim], q_w.data(), head_dim, eps);
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            apply_rmsnorm_inplace(&k_ref[(t * n_kv_heads + h) * head_dim], k_w.data(), head_dim, eps);
        }
    }
    for (int t = 0; t < n_tokens; ++t) {
        const int pos = pos_offset + t;
        for (int h = 0; h < n_q_heads; ++h) {
            apply_rope_interleaved_inplace(&q_ref[(t * n_q_heads + h) * head_dim], head_dim, pos, theta);
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            apply_rope_interleaved_inplace(&k_ref[(t * n_kv_heads + h) * head_dim], head_dim, pos, theta);
        }
    }
    std::vector<Q8_0Block> k_ref_q8(n_tokens * n_kv_heads * blocks_ph);
    std::vector<Q8_0Block> v_ref_q8(n_tokens * n_kv_heads * blocks_ph);
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_kv_heads; ++h) {
            for (int b = 0; b < blocks_ph; ++b) {
                q8_0_quantize_group32(&k_ref[(t * n_kv_heads + h) * head_dim + b * kQ8BlockElems],
                                      &k_ref_q8[(t * n_kv_heads + h) * blocks_ph + b]);
                q8_0_quantize_group32(&v_in[(t * n_kv_heads + h) * head_dim + b * kQ8BlockElems],
                                      &v_ref_q8[(t * n_kv_heads + h) * blocks_ph + b]);
            }
        }
    }

    // Exact bit-for-bit Q parity
    const auto* q_fused_f = reinterpret_cast<const float*>(q_fused.data());
    for (std::size_t i = 0; i < q_ref.size(); ++i) {
        assert(fp32_ulp_diff(q_fused_f[i], q_ref[i]) == 0);
    }
    // Exact byte-for-byte K & V Q8_0 block parity
    assert(std::memcmp(k_fused.data(), k_ref_q8.data(), k_fused.size() * sizeof(Q8_0Block)) == 0);
    assert(std::memcmp(v_fused.data(), v_ref_q8.data(), v_fused.size() * sizeof(Q8_0Block)) == 0);

    // Bounded Q8_0 dequantization error vs FP32 post-RoPE K
    float max_k_err = 0.0f;
    float deq[kQ8BlockElems];
    for (int idx = 0; idx < static_cast<int>(k_fused.size()); ++idx) {
        q8_0_dequantize_group32(&k_fused[idx], deq);
        for (int j = 0; j < kQ8BlockElems; ++j) {
            const float err = std::fabs(deq[j] - k_ref[idx * kQ8BlockElems + j]);
            if (err > max_k_err) max_k_err = err;
        }
    }
    assert(max_k_err < 0.05f);

    // Reject invalid head_dim / null pointers
    assert(!fused_qknorm_rope_kvq8_w4(nullptr, k_in.data(), v_in.data(),
                                      q_w.data(), k_w.data(),
                                      q_fused.data(), k_fused.data(), v_fused.data(),
                                      1, 1, 1, 128, 0, eps, theta));
    assert(!fused_qknorm_rope_kvq8_w4(q_in.data(), k_in.data(), v_in.data(),
                                      q_w.data(), k_w.data(),
                                      q_fused.data(), k_fused.data(), v_fused.data(),
                                      1, 1, 1, 48, 0, eps, theta));

    std::printf("[PASS] Fused QK-RMSNorm+RoPE+Q8_0 KV parity (vec4_stores=%zu, max_k_deq_err=%.4f)\n",
                vec4_stores, static_cast<double>(max_k_err));
}

void test_hbm_traffic_reduction_accounting() {
    // 8K native prefill shape: 8192 tokens, 8 KV heads, head_dim 128, FP16/BF16 (2 B)
    const auto rep = compute_kvq_hbm_traffic(8192, 8, 128, 2);
    assert(rep.kv_elems == 2u * 8192u * 8u * 128u);
    assert(rep.kv_interm_bytes == 33554432u);            // 32 MiB
    assert(rep.interm_kv_write_read_pass_bytes == 67108864u);  // 64 MiB (1 full write+read pass)
    assert(rep.eliminated_bytes >= rep.interm_kv_write_read_pass_bytes);
    assert(rep.fused_1pass_kv_bytes < rep.baseline_3pass_kv_bytes);
    assert(rep.reduction_ratio > 0.55);

    std::printf("[PASS] HBM traffic accounting (8K: baseline=%.2f MiB -> fused=%.2f MiB, saved=%.2f MiB, %.1f%% reduction)\n",
                static_cast<double>(rep.baseline_3pass_kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(rep.fused_1pass_kv_bytes) / (1024.0 * 1024.0),
                static_cast<double>(rep.eliminated_bytes) / (1024.0 * 1024.0),
                rep.reduction_ratio * 100.0);
}

}  // namespace

int main() {
    test_env_flag_default_and_parser();
    test_hardware_invariants_and_xor_swizzle();
    test_gdn_prefix_dyadic_bit_exact();
    test_gdn_prefix_and_recurrence_random_and_tails();
    test_gdn_nan_inf_subnormal_guard();
    test_fused_qknorm_rope_kvq8_parity();
    test_hbm_traffic_reduction_accounting();
    std::printf("ALL TRACK 3 WAVE 4 TESTS PASSED\n");
    return 0;
}
