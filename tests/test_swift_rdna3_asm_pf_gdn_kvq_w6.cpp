// Unit tests for Track 5 (Session 11 Part 20 — 10-Parallel Wave 6):
//   engine/src/prefill/swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp
//
// Verifies:
//   1. Default-ON switch STRATA_SWIFT_ASM_PF_GDN_KVQ_W6 (default 1; "0" disables).
//   2. Hardware/resource contract (0 B extra LDS, SCR = 0 B, 10/16 causal tiles).
//   3. Chunk-64 causal lower-triangular WMMA GDN parity vs FP64 sequential recurrence (< 5e-4).
//   4. NaN/Inf/subnormal guard in log-decay mask & tile accumulation.
//   5. Fused QK-RMSNorm + RoPE + Q8_0 KV quant parity vs unfused 3-pass reference.
//   6. 4xi8 packing round-trip and exact HBM traffic reduction accounting (66.7% intermediate).

#include "swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace w6 = strata::prefill::gdn_kvq_asm_w6;

static int g_failures = 0;

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));         \
            ++g_failures;                                                                  \
        }                                                                                  \
    } while (0)

static uint32_t xorshift32(uint32_t& state) noexcept {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

static float rand_uniform(uint32_t& state, float lo, float hi) noexcept {
    const float u = static_cast<float>(xorshift32(state) & 0x00FFFFFFu) / 16777216.0f;
    return lo + (hi - lo) * u;
}

static void test_env_switch_and_contract() {
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env(nullptr) == true, "nullptr must default ON (1)");
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env("") == true, "empty string must default ON (1)");
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env("1") == true, "'1' must be ON");
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env("true") == true, "'true' must be ON");
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env("00") == true, "'00' must remain ON");
    CHECK(w6::parse_swift_asm_pf_gdn_kvq_w6_env("0") == false, "'0' must disable");

    unsetenv("STRATA_SWIFT_ASM_PF_GDN_KVQ_W6");
    CHECK(w6::swift_asm_pf_gdn_kvq_w6_enabled_uncached() == true, "unset env must default ON");

    setenv("STRATA_SWIFT_ASM_PF_GDN_KVQ_W6", "0", 1);
    CHECK(w6::swift_asm_pf_gdn_kvq_w6_enabled_uncached() == false, "env='0' kill-switch must disable");

    setenv("STRATA_SWIFT_ASM_PF_GDN_KVQ_W6", "1", 1);
    CHECK(w6::swift_asm_pf_gdn_kvq_w6_enabled_uncached() == true, "env='1' must enable");
    unsetenv("STRATA_SWIFT_ASM_PF_GDN_KVQ_W6");

    constexpr auto c = w6::kDefaultContractW6;
    CHECK(c.is_valid(), "default W6 contract must be valid");
    CHECK(c.extra_lds_bytes == 0, "must use 0 B extra LDS");
    CHECK(c.scratch_bytes == 0, "must use SCR = 0 B");
    CHECK(c.causal_tiles == 10 && c.total_tiles == 16, "4x4 lower-triangular = 10/16 tiles");
}

static void test_gdn_chunk64_wmma_parity_vs_fp64() {
    constexpr int T  = w6::kGdnChunkTokens;  // 64
    constexpr int DK = 32;
    constexpr int DV = 32;

    uint32_t rng = 0x13579BDFu;
    std::vector<float> q(T * DK);
    std::vector<float> k(T * DK);
    std::vector<float> v(T * DV);
    std::vector<float> g(T);
    std::vector<float> h_init(DK * DV);

    // Realistic unit-variance scaled by 1/sqrt(DK) to match GDN prefill conditioning.
    const float qk_scale = 1.0f / std::sqrt(static_cast<float>(DK));
    for (auto& x : q) x = rand_uniform(rng, -1.0f, 1.0f) * qk_scale;
    for (auto& x : k) x = rand_uniform(rng, -1.0f, 1.0f) * qk_scale;
    for (auto& x : v) x = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& x : g) x = rand_uniform(rng, -0.08f, -0.002f);
    for (auto& x : h_init) x = rand_uniform(rng, -0.1f, 0.1f);

    std::vector<float>  y_wmma(T * DV, 0.0f);
    std::vector<float>  scores(T * T, -999.0f);
    std::vector<double> y_fp64(T * DV, 0.0);

    const w6::GdnWmmaChunk64Stats stats =
        w6::gdn_chunk64_causal_wmma_w6_ref(
            q.data(), k.data(), v.data(), g.data(), h_init.data(),
            y_wmma.data(), T, DK, DV, scores.data());

    w6::gdn_chunk64_sequential_fp64_ref(
        q.data(), k.data(), v.data(), g.data(), h_init.data(),
        y_fp64.data(), T, DK, DV);

    CHECK(stats.executed_tiles == 10, "Chunk-64 must execute exactly 10 lower-triangular tiles");
    CHECK(stats.skipped_tiles == 6, "Chunk-64 must skip exactly 6 upper-triangular tiles");
    CHECK(stats.extra_lds_bytes == 0, "Chunk-64 must allocate 0 B extra LDS");
    CHECK(stats.scratch_bytes == 0, "Chunk-64 must have SCR = 0 B");

    // Verify strict upper-triangular causal mask is zero.
    bool upper_zero = true;
    for (int i = 0; i < T; ++i) {
        for (int j = i + 1; j < T; ++j) {
            if (scores[i * T + j] != 0.0f) upper_zero = false;
        }
    }
    CHECK(upper_zero, "upper-triangular causal scores must be strictly 0.0f");

    double max_abs_err = 0.0;
    for (int idx = 0; idx < T * DV; ++idx) {
        CHECK(std::isfinite(y_wmma[idx]), "WMMA GDN output must be finite");
        const double err = std::fabs(static_cast<double>(y_wmma[idx]) - y_fp64[idx]);
        if (err > max_abs_err) max_abs_err = err;
    }

    std::printf("  [GDN Chunk-64 WMMA vs FP64 seq] max_abs_err = %.6e (limit < 5.0e-4)\n", max_abs_err);
    CHECK(max_abs_err < 5.0e-4, "Chunk-64 WMMA GDN parity vs FP64 sequential recurrence must be < 5e-4");
}

static void test_gdn_nan_inf_subnormal_guard() {
    constexpr int T  = 16;
    constexpr int DK = 16;
    constexpr int DV = 16;

    std::vector<float> q(T * DK, 0.1f);
    std::vector<float> k(T * DK, 0.1f);
    std::vector<float> v(T * DV, 0.2f);
    std::vector<float> g(T, -0.05f);
    std::vector<float> h_init(DK * DV, 0.05f);
    std::vector<float> y_out(T * DV, 0.0f);

    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    q[3] = qnan;
    k[5] = pinf;
    v[7] = ninf;
    g[2] = qnan;
    g[4] = -500.0f;  // triggers safe exp lower clamp
    g[6] = 500.0f;   // triggers safe exp upper clamp
    h_init[1] = 1e-42f;  // subnormal

    const auto stats = w6::gdn_chunk64_causal_wmma_w6_ref(
        q.data(), k.data(), v.data(), g.data(), h_init.data(),
        y_out.data(), T, DK, DV, nullptr);

    CHECK(stats.clamped_count > 0, "NaN/Inf/subnormal guard must record clamps");
    for (float y : y_out) {
        CHECK(std::isfinite(y), "guarded GDN output must never contain NaN/Inf");
    }
}

// Explicit unfused 3-pass reference for QK-RMSNorm + RoPE + Q8_0 KV quant.
static void unfused_3pass_qknorm_rope_kvq8_ref(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    const float* q_weight,
    const float* k_weight,
    float* q_out,
    w6::Q8_0Block* k_q8_out,
    w6::Q8_0Block* v_q8_out,
    int n_tokens,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int pos_offset,
    float eps,
    float rope_theta) {
    const int blocks_per_head = head_dim / w6::kQ8BlockElems;
    std::vector<float> q_tmp(static_cast<std::size_t>(n_tokens) * n_q_heads * head_dim);
    std::vector<float> k_tmp(static_cast<std::size_t>(n_tokens) * n_kv_heads * head_dim);
    std::vector<float> v_tmp(static_cast<std::size_t>(n_tokens) * n_kv_heads * head_dim);

    // Pass 1: RMSNorm
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_q_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * n_q_heads + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) ss += q_in[off + d] * q_in[off + d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) q_tmp[off + d] = q_in[off + d] * inv * q_weight[d];
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * n_kv_heads + h) * head_dim;
            float ss = 0.0f;
            for (int d = 0; d < head_dim; ++d) ss += k_in[off + d] * k_in[off + d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + eps);
            for (int d = 0; d < head_dim; ++d) {
                k_tmp[off + d] = k_in[off + d] * inv * k_weight[d];
                v_tmp[off + d] = v_in[off + d];
            }
        }
    }

    // Pass 2: Interleaved RoPE on Q and K
    for (int t = 0; t < n_tokens; ++t) {
        const int pos = pos_offset + t;
        auto apply_rope = [&](float* vec) {
            for (int i = 0; i < head_dim / 2; ++i) {
                const float freq = 1.0f / std::pow(
                    rope_theta, static_cast<float>(2 * i) / static_cast<float>(head_dim));
                const float ang = static_cast<float>(pos) * freq;
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                const float x0 = vec[2 * i];
                const float x1 = vec[2 * i + 1];
                vec[2 * i]     = x0 * c - x1 * s;
                vec[2 * i + 1] = x0 * s + x1 * c;
            }
        };
        for (int h = 0; h < n_q_heads; ++h) {
            apply_rope(&q_tmp[(static_cast<std::size_t>(t) * n_q_heads + h) * head_dim]);
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            apply_rope(&k_tmp[(static_cast<std::size_t>(t) * n_kv_heads + h) * head_dim]);
        }
    }

    // Pass 3: Store Q + quantize K, V to Q8_0
    q_out = std::copy(q_tmp.begin(), q_tmp.end(), q_out) - q_tmp.size();
    (void)q_out;
    for (int t = 0; t < n_tokens; ++t) {
        for (int h = 0; h < n_kv_heads; ++h) {
            const std::size_t off = (static_cast<std::size_t>(t) * n_kv_heads + h) * head_dim;
            const std::size_t boff = (static_cast<std::size_t>(t) * n_kv_heads + h) * blocks_per_head;
            for (int b = 0; b < blocks_per_head; ++b) {
                auto quant32 = [](const float* src, w6::Q8_0Block* dst) {
                    float amax = 0.0f;
                    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
                    const uint16_t d_bits = w6::f32_to_fp16_bits(amax / 127.0f);
                    const float d_rt = w6::fp16_bits_to_f32(d_bits);
                    const float inv_d = (d_rt > 0.0f) ? (1.0f / d_rt) : 0.0f;
                    dst->d_bits = d_bits;
                    for (int i = 0; i < 32; ++i) {
                        float qf = std::round(src[i] * inv_d);
                        if (qf > 127.0f) qf = 127.0f;
                        if (qf < -127.0f) qf = -127.0f;
                        dst->qs[i] = static_cast<int8_t>(qf);
                    }
                };
                quant32(&k_tmp[off + b * 32], &k_q8_out[boff + b]);
                quant32(&v_tmp[off + b * 32], &v_q8_out[boff + b]);
            }
        }
    }
}

static void test_fused_qknorm_rope_kvq8_parity() {
    constexpr int n_tokens   = 16;
    constexpr int n_q_heads  = 8;
    constexpr int n_kv_heads = 2;
    constexpr int head_dim   = 128;
    constexpr int pos_offset = 123;
    constexpr float eps      = 1e-6f;
    constexpr float theta    = 10000.0f;
    const int blocks_per_head = head_dim / w6::kQ8BlockElems;

    uint32_t rng = 0x2468ACE1u;
    std::vector<float> q_in(n_tokens * n_q_heads * head_dim);
    std::vector<float> k_in(n_tokens * n_kv_heads * head_dim);
    std::vector<float> v_in(n_tokens * n_kv_heads * head_dim);
    std::vector<float> qw(head_dim), kw(head_dim);

    for (auto& x : q_in) x = rand_uniform(rng, -2.0f, 2.0f);
    for (auto& x : k_in) x = rand_uniform(rng, -2.0f, 2.0f);
    for (auto& x : v_in) x = rand_uniform(rng, -2.0f, 2.0f);
    for (auto& x : qw)   x = rand_uniform(rng, 0.5f, 1.5f);
    for (auto& x : kw)   x = rand_uniform(rng, 0.5f, 1.5f);

    const std::size_t kv_blocks = static_cast<std::size_t>(n_tokens) * n_kv_heads * blocks_per_head;
    std::vector<float> q_fused(q_in.size()), q_ref(q_in.size());
    std::vector<w6::Q8_0Block> k_fused(kv_blocks), v_fused(kv_blocks);
    std::vector<w6::Q8_0Block> k_ref(kv_blocks), v_ref(kv_blocks);

    const bool ok = w6::fused_qknorm_rope_kvq8_w6_ref(
        q_in.data(), k_in.data(), v_in.data(), qw.data(), kw.data(),
        q_fused.data(), k_fused.data(), v_fused.data(),
        n_tokens, n_q_heads, n_kv_heads, head_dim, pos_offset, eps, theta);
    CHECK(ok, "fused_qknorm_rope_kvq8_w6_ref must succeed");

    unfused_3pass_qknorm_rope_kvq8_ref(
        q_in.data(), k_in.data(), v_in.data(), qw.data(), kw.data(),
        q_ref.data(), k_ref.data(), v_ref.data(),
        n_tokens, n_q_heads, n_kv_heads, head_dim, pos_offset, eps, theta);

    float max_q_err = 0.0f;
    for (std::size_t i = 0; i < q_fused.size(); ++i) {
        max_q_err = std::max(max_q_err, std::fabs(q_fused[i] - q_ref[i]));
    }
    CHECK(max_q_err < 1e-6f, "fused Q output must match 3-pass ref within < 1e-6");

    int k_byte_mismatches = 0;
    int v_byte_mismatches = 0;
    for (std::size_t b = 0; b < kv_blocks; ++b) {
        if (std::memcmp(&k_fused[b], &k_ref[b], sizeof(w6::Q8_0Block)) != 0) ++k_byte_mismatches;
        if (std::memcmp(&v_fused[b], &v_ref[b], sizeof(w6::Q8_0Block)) != 0) ++v_byte_mismatches;
    }
    std::printf("  [Fused QK-Norm+RoPE+Q8_0 vs 3-pass] max_q_err=%.3e k_mismatch=%d v_mismatch=%d\n",
                static_cast<double>(max_q_err), k_byte_mismatches, v_byte_mismatches);
    CHECK(k_byte_mismatches == 0, "fused K Q8_0 blocks must match 3-pass ref bit-for-bit");
    CHECK(v_byte_mismatches == 0, "fused V Q8_0 blocks must match 3-pass ref bit-for-bit");

    // Verify v_perm_b32 4xi8 pack round-trip on mixed signed bytes.
    const uint32_t packed = w6::rdna3_perm_b32_pack_4xi8(-127, -1, 0, 127);
    int8_t unpacked[4] = {};
    std::memcpy(unpacked, &packed, sizeof(unpacked));
    CHECK(unpacked[0] == -127 && unpacked[1] == -1 && unpacked[2] == 0 && unpacked[3] == 127,
          "4xi8 pack round-trip must preserve signed bytes");
}

static void test_hbm_traffic_reduction() {
    // Swift 8K prefill geometry (representative chunk-64)
    constexpr auto rep = w6::compute_kvq_hbm_traffic_w6(64, 4, 128, 2);
    CHECK(rep.interm_unfused_bytes == 3u * rep.kv_interm_bytes,
          "unfused intermediate KV round-trip must be 3x kv_interm_bytes");
    CHECK(rep.interm_fused_bytes == rep.kv_interm_bytes,
          "fused intermediate KV traffic must be 1x kv_interm_bytes");
    CHECK(rep.interm_eliminated_bytes == 2u * rep.kv_interm_bytes,
          "eliminated intermediate KV traffic must be 2x kv_interm_bytes");
    CHECK(std::fabs(rep.interm_reduction_ratio - (2.0 / 3.0)) < 1e-12,
          "intermediate FP16/BF16 KV HBM traffic reduction must be exactly 66.7% (2/3)");
    CHECK(rep.total_1pass_bytes < rep.total_3pass_bytes,
          "total 1-pass bytes must be strictly less than 3-pass bytes");

    std::printf("  [HBM Traffic W6 chunk-64] interm: %zu B -> %zu B (%.2f%% reduction), "
                "total 3-pass->1-pass: %zu B -> %zu B (%.2f%% reduction)\n",
                rep.interm_unfused_bytes, rep.interm_fused_bytes, rep.interm_reduction_ratio * 100.0,
                rep.total_3pass_bytes, rep.total_1pass_bytes, rep.total_reduction_ratio * 100.0);
}

int main() {
    std::printf("Running Wave 6 Track 5 tests (swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101)...\n");
    test_env_switch_and_contract();
    test_gdn_chunk64_wmma_parity_vs_fp64();
    test_gdn_nan_inf_subnormal_guard();
    test_fused_qknorm_rope_kvq8_parity();
    test_hbm_traffic_reduction();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED with %d error(s).\n", g_failures);
        return 1;
    }
    std::printf("ALL Wave 6 Track 5 tests PASSED.\n");
    return 0;
}
