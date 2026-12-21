// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w10_deterministic_smoothk_chunk.cpp
// Unit tests for Track 8 (Wave 10 / Session 11 Part 24):
//   rdna3_w10_deterministic_smoothk_chunk_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w10_deterministic_smoothk_chunk_gfx1101.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace w10 = strata::kernels::w10_deterministic_smoothk_chunk;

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

static bool float_vec_bit_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

static std::vector<float> make_random_tensor(int num_heads, int seq_len, int head_dim,
                                             w10::TensorLayout layout, uint32_t seed,
                                             float dc_bias = 0.0f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> bias_dist(-dc_bias, dc_bias);

    std::vector<float> channel_bias(static_cast<std::size_t>(num_heads * head_dim), 0.0f);
    if (dc_bias > 0.0f) {
        for (float& b : channel_bias) b = bias_dist(rng);
    }

    std::vector<float> out(static_cast<std::size_t>(num_heads) *
                           static_cast<std::size_t>(seq_len) *
                           static_cast<std::size_t>(head_dim), 0.0f);
    for (int h = 0; h < num_heads; ++h) {
        for (int n = 0; n < seq_len; ++n) {
            for (int d = 0; d < head_dim; ++d) {
                const std::size_t off =
                    w10::tensor_offset(layout, h, n, d, num_heads, seq_len, head_dim);
                const float b = channel_bias[static_cast<std::size_t>(h * head_dim + d)];
                out[off] = dist(rng) + b;
            }
        }
    }
    return out;
}

static void test_budgets_primitives_and_kill_switch() {
    check(w10::kWaveSize == 32, "budget: Wave32");
    check(w10::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w10::kChunkSize == 64, "budget: fixed chunk = 64");
    check(w10::kExtraLdsBytes == 0u, "budget: 0 B extra LDS");
    check(w10::kScratchBytes == 0u, "budget: 0 B scratch");

    // Host fallback primitive checks
    const float rcp4 = w10::rdna3_rcp_f32(4.0f);
    check(rcp4 == 0.25f, "primitive: rdna3_rcp_f32(4.0f) == 0.25f");
    check(w10::rdna3_rcp_f32(0.0f) == 0.0f, "primitive: rdna3_rcp_f32(0.0f) == 0.0f");
    check(w10::rdna3_ds_swizzle_xor_b32<16u>(0x12345678u) == 0x12345678u,
          "primitive: ds_swizzle host identity");

    const uint32_t packed = w10::pack_i8x4_perm_w10(-1, 2, -127, 127);
    check((packed & 0xFFu) == 0xFFu &&
              ((packed >> 8) & 0xFFu) == 0x02u &&
              ((packed >> 16) & 0xFFu) == 0x81u &&
              ((packed >> 24) & 0xFFu) == 0x7Fu,
          "primitive: pack_i8x4_perm_w10 exact byte order");

    // Sign-extension path in rdna3_perm_b32 host fallback (sel >= 8)
    const uint32_t sext = w10::rdna3_perm_b32(0x80000000u, 0x7F000000u, 0x0C080400u);
    check(sext == 0xFF000000u, "primitive: rdna3_perm_b32 sign-fill matches ISA");

    // Env kill-switch checks
    unsetenv("STRATA_W10_DETERMINISTIC_SMOOTHK");
    check(w10::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_W10_DETERMINISTIC_SMOOTHK", "", 1);
    check(w10::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_W10_DETERMINISTIC_SMOOTHK", "1", 1);
    check(w10::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_W10_DETERMINISTIC_SMOOTHK", "0", 1);
    check(w10::env_enabled() == false, "env: '0' disables (kill-switch)");

    // Verify kill-switch actually disables SmoothK centering and log2(e) fusion
    const int H = 2, N = 64, D = 32;
    const auto q = make_random_tensor(H, N, D, w10::TensorLayout::HND, 101u);
    const auto k = make_random_tensor(H, N, D, w10::TensorLayout::HND, 202u, 10.0f);

    const auto qk_off = w10::quantize_qk_int8_fused_log2e_w10(
        q.data(), k.data(), H, N, D, w10::TensorLayout::HND);
    check(qk_off.smoothk_applied == false, "kill-switch=0: smoothk_applied == false");
    check(qk_off.fused_log2e_applied == false, "kill-switch=0: fused_log2e_applied == false");
    bool mean_all_zero = true;
    for (float m : qk_off.k_mean) {
        if (m != 0.0f) mean_all_zero = false;
    }
    check(mean_all_zero, "kill-switch=0: k_mean all zero");

    unsetenv("STRATA_W10_DETERMINISTIC_SMOOTHK");
    const auto qk_on = w10::quantize_qk_int8_fused_log2e_w10(
        q.data(), k.data(), H, N, D, w10::TensorLayout::HND);
    check(qk_on.smoothk_applied == true, "kill-switch default ON: smoothk_applied == true");
    check(qk_on.fused_log2e_applied == true,
          "kill-switch default ON: fused_log2e_applied == true");

    // Verify scale ratio matches sm_scale * kLog2E
    const float expected_ratio = qk_on.sm_scale * w10::kLog2E;
    const float got_ratio = qk_on.q_scale[0] / qk_off.q_scale[0];
    check(std::fabs(got_ratio - expected_ratio) <= 1e-6f,
          "kill-switch: q_scale ratio equals sm_scale * kLog2E");
}

static void test_bit_exact_determinism_reversed_schedules() {
    const int H = 4, N = 260, D = 64;
    const int num_chunks = (N + w10::kChunkSize - 1) / w10::kChunkSize;
    check(num_chunks == 5, "determinism: 260/64 == 5 chunks");

    std::vector<int> sched_fwd(static_cast<std::size_t>(num_chunks));
    std::vector<int> sched_rev(static_cast<std::size_t>(num_chunks));
    std::vector<int> sched_shuf(static_cast<std::size_t>(num_chunks));
    for (int i = 0; i < num_chunks; ++i) {
        sched_fwd[static_cast<std::size_t>(i)] = i;
        sched_rev[static_cast<std::size_t>(i)] = num_chunks - 1 - i;
        sched_shuf[static_cast<std::size_t>(i)] = i;
    }
    std::mt19937 rng(42u);
    std::shuffle(sched_shuf.begin(), sched_shuf.end(), rng);

    int det_pass_layouts = 0;
    for (w10::TensorLayout layout : {w10::TensorLayout::HND, w10::TensorLayout::NHD}) {
        const auto x = make_random_tensor(H, N, D, layout, 777u, 5.0f);
        const auto s_fwd = w10::deterministic_chunked_seq_mean_absmax_w10(
            x.data(), H, N, D, layout, sched_fwd.data());
        const auto s_rev = w10::deterministic_chunked_seq_mean_absmax_w10(
            x.data(), H, N, D, layout, sched_rev.data());
        const auto s_shuf = w10::deterministic_chunked_seq_mean_absmax_w10(
            x.data(), H, N, D, layout, sched_shuf.data());

        const bool mean_eq_rev = float_vec_bit_equal(s_fwd.seq_mean, s_rev.seq_mean);
        const bool amax_eq_rev = float_vec_bit_equal(s_fwd.seq_absmax, s_rev.seq_absmax);
        const bool mean_eq_shuf = float_vec_bit_equal(s_fwd.seq_mean, s_shuf.seq_mean);
        const bool amax_eq_shuf = float_vec_bit_equal(s_fwd.seq_absmax, s_shuf.seq_absmax);

        const bool is_hnd = (layout == w10::TensorLayout::HND);
        check(mean_eq_rev && amax_eq_rev,
              is_hnd ? "determinism HND: bit-exact fwd vs reversed chunk schedule"
                     : "determinism NHD: bit-exact fwd vs reversed chunk schedule");
        check(mean_eq_shuf && amax_eq_shuf,
              is_hnd ? "determinism HND: bit-exact fwd vs shuffled chunk schedule"
                     : "determinism NHD: bit-exact fwd vs shuffled chunk schedule");

        // Quantized outputs must also be bit-identical across reversed schedule
        const auto q = make_random_tensor(H, N, D, layout, 888u);
        const auto qk_fwd = w10::quantize_qk_int8_fused_log2e_w10(
            q.data(), x.data(), H, N, D, layout, 0.0f, true, sched_fwd.data());
        const auto qk_rev = w10::quantize_qk_int8_fused_log2e_w10(
            q.data(), x.data(), H, N, D, layout, 0.0f, true, sched_rev.data());
        check(qk_fwd.q_i8 == qk_rev.q_i8 && qk_fwd.k_i8 == qk_rev.k_i8 &&
                  float_vec_bit_equal(qk_fwd.q_scale, qk_rev.q_scale) &&
                  float_vec_bit_equal(qk_fwd.k_scale, qk_rev.k_scale),
              is_hnd ? "determinism HND: quantize_qk bit-exact fwd vs reversed"
                     : "determinism NHD: quantize_qk bit-exact fwd vs reversed");
        if (mean_eq_rev && amax_eq_rev && mean_eq_shuf && amax_eq_shuf) {
            ++det_pass_layouts;
        }
    }
    std::printf("[METRIC] bit_exact_layouts=%d/2 chunks=%d\n", det_pass_layouts, num_chunks);
}

static void test_smoothk_fused_log2e_accuracy_and_tails() {
    const int seq_lens[] = {37, 130, 128};
    const int H = 2, D = 64;

    double overall_max_rel_err = 0.0;
    double overall_max_abs_err = 0.0;

    for (int N : seq_lens) {
        for (w10::TensorLayout layout : {w10::TensorLayout::HND, w10::TensorLayout::NHD}) {
            const auto q = make_random_tensor(H, N, D, layout, static_cast<uint32_t>(300 + N));
            // Strong DC bias per channel on K (typical LLM RoPE/SmoothK outlier regime).
            const auto k =
                make_random_tensor(H, N, D, layout, static_cast<uint32_t>(500 + N), 12.0f);

            const auto qk = w10::quantize_qk_int8_fused_log2e_w10(
                q.data(), k.data(), H, N, D, layout);

            const int expected_blocks = (N + w10::kDefaultBlockSize - 1) / w10::kDefaultBlockSize;
            const int expected_padded = expected_blocks * w10::kDefaultBlockSize;
            check(qk.num_blocks == expected_blocks && qk.padded_seq_len == expected_padded,
                  "tail: num_blocks and padded_seq_len match ceil(N/64)*64");

            // Zero-padded tail verification
            bool tail_zero = true;
            for (int h = 0; h < H; ++h) {
                const std::size_t h_base = static_cast<std::size_t>(h) *
                                           static_cast<std::size_t>(qk.padded_seq_len) *
                                           static_cast<std::size_t>(D);
                for (int n = N; n < qk.padded_seq_len; ++n) {
                    for (int d = 0; d < D; ++d) {
                        const std::size_t idx =
                            h_base + static_cast<std::size_t>(n) * static_cast<std::size_t>(D) +
                            static_cast<std::size_t>(d);
                        if (qk.q_i8[idx] != 0 || qk.k_i8[idx] != 0) {
                            tail_zero = false;
                        }
                    }
                }
            }
            check(tail_zero, "tail: all padded rows n >= seq_len strictly zero in q_i8 & k_i8");

            // Compare quantized Q @ K_centered^T * d_q * d_k against FP64 exact reference.
            const double sm_scale_d = 1.0 / std::sqrt(static_cast<double>(D));
            const double log2e_d = static_cast<double>(w10::kLog2E);

            double max_ref = 0.0;
            double max_abs_err = 0.0;
            double max_rel_err = 0.0;

            for (int h = 0; h < H; ++h) {
                const std::size_t h_mean_base =
                    static_cast<std::size_t>(h) * static_cast<std::size_t>(D);
                const std::size_t h_out_base = static_cast<std::size_t>(h) *
                                               static_cast<std::size_t>(qk.padded_seq_len) *
                                               static_cast<std::size_t>(D);

                // FP64 mean per channel for reference
                std::vector<double> mean_d(static_cast<std::size_t>(D), 0.0);
                for (int n = 0; n < N; ++n) {
                    for (int d = 0; d < D; ++d) {
                        mean_d[static_cast<std::size_t>(d)] += static_cast<double>(
                            k[w10::tensor_offset(layout, h, n, d, H, N, D)]);
                    }
                }
                for (int d = 0; d < D; ++d) {
                    mean_d[static_cast<std::size_t>(d)] /= static_cast<double>(N);
                }

                // Sample Q rows against K rows across all blocks including tail block
                for (int qi = 0; qi < N; qi += 7) {
                    const int qb = qi / w10::kDefaultBlockSize;
                    const double dq = static_cast<double>(
                        qk.q_scale[static_cast<std::size_t>(h * qk.num_blocks + qb)]);
                    for (int kj = 0; kj < N; kj += 5) {
                        const int kb = kj / w10::kDefaultBlockSize;
                        const double dk = static_cast<double>(
                            qk.k_scale[static_cast<std::size_t>(h * qk.num_blocks + kb)]);

                        int32_t dot_i32 = 0;
                        double ref = 0.0;
                        for (int d = 0; d < D; ++d) {
                            const int32_t qv = static_cast<int32_t>(
                                qk.q_i8[h_out_base + static_cast<std::size_t>(qi * D + d)]);
                            const int32_t kv = static_cast<int32_t>(
                                qk.k_i8[h_out_base + static_cast<std::size_t>(kj * D + d)]);
                            dot_i32 += qv * kv;

                            const double qf = static_cast<double>(
                                q[w10::tensor_offset(layout, h, qi, d, H, N, D)]);
                            const double kf = static_cast<double>(
                                k[w10::tensor_offset(layout, h, kj, d, H, N, D)]) -
                                mean_d[static_cast<std::size_t>(d)];
                            ref += qf * kf;
                        }
                        ref *= sm_scale_d * log2e_d;
                        const double got = static_cast<double>(dot_i32) * dq * dk;
                        const double abs_e = std::fabs(got - ref);
                        if (abs_e > max_abs_err) max_abs_err = abs_e;
                        if (std::fabs(ref) > max_ref) max_ref = std::fabs(ref);
                        (void)h_mean_base;
                    }
                }
            }
            max_rel_err = (max_ref > 0.0) ? (max_abs_err / max_ref) : 0.0;
            if (max_rel_err > overall_max_rel_err) overall_max_rel_err = max_rel_err;
            if (max_abs_err > overall_max_abs_err) overall_max_abs_err = max_abs_err;

            char label[128];
            std::snprintf(label, sizeof(label),
                          "accuracy: N=%d %s max_rel_err <= 2e-2",
                          N, (layout == w10::TensorLayout::HND) ? "HND" : "NHD");
            check(max_rel_err <= 2e-2, label);
        }
    }

    // Zero-tensor edge case safety
    const std::vector<float> zeros(static_cast<std::size_t>(2 * 37 * 64), 0.0f);
    const auto qk_zero = w10::quantize_qk_int8_fused_log2e_w10(
        zeros.data(), zeros.data(), 2, 37, 64, w10::TensorLayout::HND);
    bool scales_zero = true;
    for (float s : qk_zero.q_scale) {
        if (s != 0.0f) scales_zero = false;
    }
    for (float s : qk_zero.k_scale) {
        if (s != 0.0f) scales_zero = false;
    }
    check(scales_zero, "edge: all-zero input yields exact zero scales without NaN");

    std::printf("[METRIC] qk_max_rel_err=%.5f qk_max_abs_err=%.5f\n",
                overall_max_rel_err, overall_max_abs_err);
}

int main() {
    test_budgets_primitives_and_kill_switch();
    test_bit_exact_determinism_reversed_schedules();
    test_smoothk_fused_log2e_accuracy_and_tails();

    std::printf("PASS=%d FAIL=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
