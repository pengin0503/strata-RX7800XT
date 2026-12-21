// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w11_deferred_moe_hc_qsa.cpp
// Unit tests for Wave 11 Track 5:
//   swift_w11_deferred_moe_hc_qsa_gfx1101.hpp

#include "../engine/src/kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w11 = strata::kernels::swift_w11_deferred_moe_hc_qsa;

static int g_passed = 0;
static int g_failed = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static void test_env_gate_and_launch_accounting() {
    unsetenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    check(w11::env_enabled(), "env: default ON when unset");

    setenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA", "", 1);
    check(w11::env_enabled(), "env: default ON when empty");

    setenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA", "1", 1);
    check(w11::env_enabled(), "env: ON when set to '1'");

    setenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA", "0", 1);
    check(!w11::env_enabled(), "env: OFF when set to '0'");

    const auto off_stats = w11::compute_deferred_moe_launch_stats(
        w11::kA3bLayers, w11::kA3bHiddenDim, false);
    check(off_stats.valid(), "accounting: OFF valid");
    check(off_stats.baseline_moe_combine_launches == 40u, "accounting: OFF baseline=40");
    check(off_stats.fused_moe_combine_launches == 40u, "accounting: OFF fused=40");
    check(off_stats.eliminated_moe_combine_launches == 0u, "accounting: OFF eliminated=0");

    unsetenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    const auto on_stats = w11::compute_deferred_moe_launch_stats(
        w11::kA3bLayers, w11::kA3bHiddenDim, w11::env_enabled());
    check(on_stats.valid(), "accounting: ON valid");
    check(on_stats.num_layers == 40u, "accounting: 40 layers");
    check(on_stats.hidden_dim == 2048u, "accounting: 2048 hidden_dim");
    check(on_stats.baseline_moe_combine_launches == 40u, "accounting: ON baseline=40");
    check(on_stats.fused_moe_combine_launches == 1u, "accounting: ON fused=1");
    check(on_stats.eliminated_moe_combine_launches == 39u, "accounting: ON eliminated=39");
    check(on_stats.lds_bytes == 0u && on_stats.scratch_bytes == 0u, "accounting: 0 B LDS & SCR");

    std::printf("  [ACCOUNTING] A3B 40L x 2048: baseline=%zu fused=%zu eliminated=%zu\n",
                on_stats.baseline_moe_combine_launches,
                on_stats.fused_moe_combine_launches,
                on_stats.eliminated_moe_combine_launches);
}

static void test_hc_fused_read_parity() {
    unsetenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    constexpr std::size_t H = w11::kA3bHiddenDim;  // 2048
    constexpr std::size_t E = 8u;
    constexpr float       kEps = w11::kDefaultRmsEps;

    std::mt19937 rng(20261221u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> wdist(0.05f, 0.25f);

    std::vector<float> expert_outputs(E * H);
    std::vector<float> expert_weights(E);
    std::vector<float> shared_out(H);
    std::vector<float> residual_in(H);
    std::vector<float> rms_weight(H);

    for (auto& v : expert_outputs) v = dist(rng);
    for (auto& w : expert_weights) w = wdist(rng);
    for (auto& v : shared_out) v = dist(rng);
    for (auto& v : residual_in) v = dist(rng);
    for (auto& v : rms_weight) v = 0.5f + std::fabs(dist(rng));

    // Independent eager reference: Pass 1 (moe_combine), Pass 2 (residual add + RMSNorm).
    std::vector<float> ref_combined(H, 0.0f);
    for (std::size_t d = 0u; d < H; ++d) {
        float c = shared_out[d];
        for (std::size_t e = 0u; e < E; ++e) {
            c = std::fmaf(expert_weights[e], expert_outputs[e * H + d], c);
        }
        ref_combined[d] = c;
    }

    std::vector<float> ref_res(H, 0.0f);
    float sum_sq = 0.0f;
    for (std::size_t d = 0u; d < H; ++d) {
        ref_res[d] = residual_in[d] + ref_combined[d];
        sum_sq = std::fmaf(ref_res[d], ref_res[d], sum_sq);
    }
    const float inv_rms = 1.0f / std::sqrt(sum_sq / static_cast<float>(H) + kEps);
    std::vector<float> ref_norm(H, 0.0f);
    for (std::size_t d = 0u; d < H; ++d) {
        ref_norm[d] = ref_res[d] * inv_rms * rms_weight[d];
    }

    std::vector<float> got_res(H, 0.0f);
    std::vector<float> got_norm(H, 0.0f);
    const auto stats = w11::hc_fused_read_deferred_moe_combine(
        expert_outputs.data(), expert_weights.data(), shared_out.data(),
        residual_in.data(), rms_weight.data(), got_res.data(), got_norm.data(),
        H, E, kEps);

    float max_abs_err = 0.0f;
    float max_res_err = 0.0f;
    for (std::size_t d = 0u; d < H; ++d) {
        max_abs_err = std::max(max_abs_err, std::fabs(got_norm[d] - ref_norm[d]));
        max_res_err = std::max(max_res_err, std::fabs(got_res[d] - ref_res[d]));
    }

    check(stats.used_fused_fast_path, "hc_fused_read: fast path active");
    check(stats.launch_saved == 1, "hc_fused_read: 1 launch saved");
    check(stats.hbm_roundtrip_saved == 2u * H * sizeof(float), "hc_fused_read: HBM roundtrip saved");
    check(max_abs_err <= 1e-6f, "hc_fused_read: norm max_abs_err <= 1e-6");
    check(max_res_err <= 1e-6f, "hc_fused_read: residual max_abs_err <= 1e-6");

    std::printf("  [HC_FUSED_READ] H=%zu E=%zu max_abs_err=%.3e max_res_err=%.3e saved_hbm=%zu B\n",
                H, E, static_cast<double>(max_abs_err),
                static_cast<double>(max_res_err), stats.hbm_roundtrip_saved);
}

static void test_qsa_fused_kq_postproc_parity() {
    unsetenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    constexpr std::size_t num_heads = 4u;
    constexpr std::size_t head_dim  = 64u;
    constexpr std::size_t half_dim  = head_dim / 2u;
    constexpr std::size_t in_dim    = 128u;
    constexpr float       kEps      = w11::kDefaultRmsEps;

    std::mt19937 rng(987654u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> x(in_dim);
    std::vector<float> w_q(num_heads * head_dim * in_dim);
    std::vector<float> w_k(num_heads * head_dim * in_dim);
    std::vector<float> q_norm_w(head_dim);
    std::vector<float> k_norm_w(head_dim);
    std::vector<float> rope_cos(half_dim);
    std::vector<float> rope_sin(half_dim);

    for (auto& v : x) v = dist(rng);
    for (auto& v : w_q) v = dist(rng);
    for (auto& v : w_k) v = dist(rng);
    for (auto& v : q_norm_w) v = 0.8f + 0.4f * std::fabs(dist(rng));
    for (auto& v : k_norm_w) v = 0.8f + 0.4f * std::fabs(dist(rng));
    for (std::size_t i = 0u; i < half_dim; ++i) {
        const float angle = 0.1f * static_cast<float>(i);
        rope_cos[i] = std::cos(angle);
        rope_sin[i] = std::sin(angle);
    }

    // Independent 3-pass reference: projection -> RMSNorm -> RoPE -> FP16.
    std::vector<float> q_proj(num_heads * head_dim, 0.0f);
    std::vector<float> k_proj(num_heads * head_dim, 0.0f);
    for (std::size_t r = 0u; r < num_heads * head_dim; ++r) {
        float aq = 0.0f, ak = 0.0f;
        for (std::size_t j = 0u; j < in_dim; ++j) {
            aq = std::fmaf(w_q[r * in_dim + j], x[j], aq);
            ak = std::fmaf(w_k[r * in_dim + j], x[j], ak);
        }
        q_proj[r] = aq;
        k_proj[r] = ak;
    }

    std::vector<std::uint16_t> ref_q_fp16(num_heads * head_dim, 0u);
    std::vector<std::uint16_t> ref_k_fp16(num_heads * head_dim, 0u);
    for (std::size_t h = 0u; h < num_heads; ++h) {
        const std::size_t base = h * head_dim;
        float qsq = 0.0f, ksq = 0.0f;
        for (std::size_t i = 0u; i < head_dim; ++i) {
            qsq = std::fmaf(q_proj[base + i], q_proj[base + i], qsq);
            ksq = std::fmaf(k_proj[base + i], k_proj[base + i], ksq);
        }
        const float qinv = 1.0f / std::sqrt(qsq / static_cast<float>(head_dim) + kEps);
        const float kinv = 1.0f / std::sqrt(ksq / static_cast<float>(head_dim) + kEps);
        for (std::size_t i = 0u; i < half_dim; ++i) {
            const float qn0 = q_proj[base + i] * qinv * q_norm_w[i];
            const float qn1 = q_proj[base + i + half_dim] * qinv * q_norm_w[i + half_dim];
            const float kn0 = k_proj[base + i] * kinv * k_norm_w[i];
            const float kn1 = k_proj[base + i + half_dim] * kinv * k_norm_w[i + half_dim];
            const float c = rope_cos[i];
            const float s = rope_sin[i];
            ref_q_fp16[base + i]            = w11::fp32_to_fp16_rne(std::fmaf(qn0, c, -qn1 * s));
            ref_q_fp16[base + i + half_dim] = w11::fp32_to_fp16_rne(std::fmaf(qn0, s,  qn1 * c));
            ref_k_fp16[base + i]            = w11::fp32_to_fp16_rne(std::fmaf(kn0, c, -kn1 * s));
            ref_k_fp16[base + i + half_dim] = w11::fp32_to_fp16_rne(std::fmaf(kn0, s,  kn1 * c));
        }
    }

    std::vector<std::uint16_t> got_q_fp16(num_heads * head_dim, 0u);
    std::vector<std::uint16_t> got_k_fp16(num_heads * head_dim, 0u);
    const auto stats = w11::qsa_fused_kq_postproc(
        x.data(), w_q.data(), w_k.data(), q_norm_w.data(), k_norm_w.data(),
        rope_cos.data(), rope_sin.data(), got_q_fp16.data(), got_k_fp16.data(),
        num_heads, head_dim, in_dim, kEps);

    float max_q_err = 0.0f;
    float max_k_err = 0.0f;
    std::size_t q_bit_diff = 0u;
    std::size_t k_bit_diff = 0u;
    for (std::size_t i = 0u; i < num_heads * head_dim; ++i) {
        if (got_q_fp16[i] != ref_q_fp16[i]) ++q_bit_diff;
        if (got_k_fp16[i] != ref_k_fp16[i]) ++k_bit_diff;
        max_q_err = std::max(max_q_err, std::fabs(w11::fp16_to_fp32(got_q_fp16[i]) - w11::fp16_to_fp32(ref_q_fp16[i])));
        max_k_err = std::max(max_k_err, std::fabs(w11::fp16_to_fp32(got_k_fp16[i]) - w11::fp16_to_fp32(ref_k_fp16[i])));
    }

    check(stats.used_fused_fast_path, "qsa_fused_kq: fast path active");
    check(stats.launches_saved == 1, "qsa_fused_kq: 1 launch saved");
    check(max_q_err <= 2e-3f, "qsa_fused_kq: Q max_err <= 2e-3 (fp16)");
    check(max_k_err <= 2e-3f, "qsa_fused_kq: K max_err <= 2e-3 (fp16)");

    std::printf("  [QSA_FUSED_KQ] heads=%zu D=%zu q_max_err=%.3e k_max_err=%.3e bit_diff=%zu/%zu\n",
                num_heads, head_dim, static_cast<double>(max_q_err),
                static_cast<double>(max_k_err), q_bit_diff, k_bit_diff);
}

static void test_attn_merge_gate_q8_bit_exact() {
    unsetenv("STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA");
    constexpr std::size_t total_dim  = 2048u;
    constexpr std::size_t num_splits = 4u;
    constexpr std::size_t n_blocks   = total_dim / w11::kQ8_1BlockSize;

    std::mt19937 rng(3141592u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
    std::uniform_real_distribution<float> wdist(0.1f, 0.5f);

    std::vector<float> split_outputs(num_splits * total_dim);
    std::vector<float> split_weights(num_splits);
    std::vector<float> gate_logits(total_dim);

    for (auto& v : split_outputs) v = dist(rng);
    float wsum = 0.0f;
    for (auto& w : split_weights) { w = wdist(rng); wsum += w; }
    for (auto& w : split_weights) w /= wsum;
    for (auto& v : gate_logits) v = dist(rng);

    // Independent 3-pass reference: merge -> sigmoid gate -> Q8_1 quantize.
    std::vector<float> merged(total_dim, 0.0f);
    for (std::size_t d = 0u; d < total_dim; ++d) {
        float acc = 0.0f;
        for (std::size_t s = 0u; s < num_splits; ++s) {
            acc = std::fmaf(split_weights[s], split_outputs[s * total_dim + d], acc);
        }
        merged[d] = acc * (1.0f / (1.0f + std::exp(-gate_logits[d])));
    }

    std::vector<w11::BlockQ8_1> ref(n_blocks);
    for (std::size_t b = 0u; b < n_blocks; ++b) {
        const std::size_t base = b * 32u;
        float amax = 0.0f;
        for (std::size_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(merged[base + i]));
        if (amax == 0.0f) {
            ref[b].d_bits = 0u;
            ref[b].s_bits = 0u;
            std::memset(ref[b].qs, 0, 32u);
        } else {
            ref[b].d_bits = w11::fp32_to_fp16_rne(amax / 127.0f);
            const float inv_d = 127.0f * (1.0f / amax);
            std::int32_t qsum = 0;
            for (std::size_t i = 0u; i < 32u; ++i) {
                const long qi = std::lrintf(merged[base + i] * inv_d);
                const std::int8_t q8 = static_cast<std::int8_t>(std::clamp(qi, -127L, 127L));
                ref[b].qs[i] = q8;
                qsum += q8;
            }
            ref[b].s_bits = w11::fp32_to_fp16_rne(w11::fp16_to_fp32(ref[b].d_bits) * static_cast<float>(qsum));
        }
    }

    std::vector<w11::BlockQ8_1> got(n_blocks);
    const auto stats = w11::attn_merge_gate_q8(
        split_outputs.data(), split_weights.data(), gate_logits.data(),
        got.data(), total_dim, num_splits);

    const int cmp = std::memcmp(ref.data(), got.data(), n_blocks * sizeof(w11::BlockQ8_1));
    check(cmp == 0, "attn_merge_gate_q8: bit-exact Q8_1 parity");
    check(stats.used_fused_fast_path, "attn_merge_gate_q8: fast path active");
    check(stats.q8_blocks_written == n_blocks, "attn_merge_gate_q8: block count exact");
    check(stats.q8_bytes_written == n_blocks * 36u, "attn_merge_gate_q8: byte count exact");
    check(stats.launches_saved == 2, "attn_merge_gate_q8: 2 launches saved");

    std::printf("  [ATTN_MERGE_GATE_Q8] dim=%zu splits=%zu blocks=%zu q8_bytes=%zu bit_exact=%s\n",
                total_dim, num_splits, n_blocks, stats.q8_bytes_written,
                (cmp == 0 ? "YES" : "NO"));
}

int main() {
    std::printf("Wave 11 Track 5: swift_w11_deferred_moe_hc_qsa_gfx1101\n");
    test_env_gate_and_launch_accounting();
    test_hc_fused_read_parity();
    test_qsa_fused_kq_postproc_parity();
    test_attn_merge_gate_q8_bit_exact();
    std::printf("Summary: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
