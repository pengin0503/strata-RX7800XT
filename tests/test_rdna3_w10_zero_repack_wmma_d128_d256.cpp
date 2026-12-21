// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_rdna3_w10_zero_repack_wmma_d128_d256.cpp
// Host unit tests for engine/src/kernels/hip/rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp

#include "../engine/src/kernels/hip/rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace strata::kernels::rdna3_w10_zero_repack_wmma;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

// Independent two-pass FP32 reference attention (contiguous layout).
void ref_attention_f32(
    const float* q,
    int64_t q_tok_stride,
    int64_t q_head_stride,
    const float* k,
    int64_t k_tok_stride,
    int64_t k_head_stride,
    const float* v,
    int64_t v_tok_stride,
    int64_t v_head_stride,
    float* out,
    int64_t o_tok_stride,
    int64_t o_head_stride,
    int q_len,
    int kv_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale,
    bool causal,
    int q_pos_offset = 0) {
    const int group = num_q_heads / num_kv_heads;
    std::vector<float> scores(static_cast<size_t>(kv_len), 0.0f);

    for (int qh = 0; qh < num_q_heads; ++qh) {
        const int kvh = qh / group;
        for (int qi = 0; qi < q_len; ++qi) {
            const float* q_row = q + static_cast<int64_t>(qi) * q_tok_stride +
                                 static_cast<int64_t>(qh) * q_head_stride;
            float* o_row = out + static_cast<int64_t>(qi) * o_tok_stride +
                           static_cast<int64_t>(qh) * o_head_stride;
            const int max_ki = causal
                                   ? std::min(kv_len - 1, qi + q_pos_offset)
                                   : (kv_len - 1);
            if (max_ki < 0) {
                for (int d = 0; d < head_dim; ++d) {
                    o_row[d] = 0.0f;
                }
                continue;
            }

            double max_s = -std::numeric_limits<double>::infinity();
            for (int ki = 0; ki <= max_ki; ++ki) {
                const float* k_row = k + static_cast<int64_t>(ki) * k_tok_stride +
                                     static_cast<int64_t>(kvh) * k_head_stride;
                double dot = 0.0;
                for (int d = 0; d < head_dim; ++d) {
                    dot += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
                }
                const double s = dot * static_cast<double>(scale);
                scores[static_cast<size_t>(ki)] = static_cast<float>(s);
                if (s > max_s) {
                    max_s = s;
                }
            }

            double denom = 0.0;
            std::vector<double> probs(static_cast<size_t>(max_ki + 1), 0.0);
            for (int ki = 0; ki <= max_ki; ++ki) {
                const double e = std::exp(static_cast<double>(scores[static_cast<size_t>(ki)]) - max_s);
                probs[static_cast<size_t>(ki)] = e;
                denom += e;
            }

            for (int d = 0; d < head_dim; ++d) {
                double acc = 0.0;
                for (int ki = 0; ki <= max_ki; ++ki) {
                    const float* v_row = v + static_cast<int64_t>(ki) * v_tok_stride +
                                         static_cast<int64_t>(kvh) * v_head_stride;
                    acc += probs[static_cast<size_t>(ki)] * static_cast<double>(v_row[d]);
                }
                o_row[d] = static_cast<float>(acc / denom);
            }
        }
    }
}

void test_static_contracts() {
    static_assert(ZeroRepackWmmaAttnD64::kKTiles == 4, "D=64 must have 4 K_tiles");
    static_assert(ZeroRepackWmmaAttnD128::kKTiles == 8, "D=128 must have 8 K_tiles");
    static_assert(ZeroRepackWmmaAttnD256::kKTiles == 16, "D=256 must have 16 K_tiles");

    static_assert(ZeroRepackWmmaAttnD64::kRepackLdsBytes == 0, "D=64 repack_lds_bytes == 0");
    static_assert(ZeroRepackWmmaAttnD128::kRepackLdsBytes == 0, "D=128 repack_lds_bytes == 0");
    static_assert(ZeroRepackWmmaAttnD256::kRepackLdsBytes == 0, "D=256 repack_lds_bytes == 0");

    static_assert(ZeroRepackWmmaAttnD64::kRepackCopies == 0, "D=64 repack_copies == 0");
    static_assert(ZeroRepackWmmaAttnD128::kRepackCopies == 0, "D=128 repack_copies == 0");
    static_assert(ZeroRepackWmmaAttnD256::kRepackCopies == 0, "D=256 repack_copies == 0");

    static_assert(ZeroRepackWmmaAttnD64::kScratchBytes == 0, "D=64 SCR == 0");
    static_assert(ZeroRepackWmmaAttnD128::kScratchBytes == 0, "D=128 SCR == 0");
    static_assert(ZeroRepackWmmaAttnD256::kScratchBytes == 0, "D=256 SCR == 0");

    static_assert(ZeroRepackWmmaAttnD64::kEstimatedVgpr <= 64, "D=64 VGPR <= 64");
    static_assert(ZeroRepackWmmaAttnD128::kEstimatedVgpr <= 64, "D=128 VGPR <= 64");
    static_assert(ZeroRepackWmmaAttnD256::kEstimatedVgpr <= 96, "D=256 VGPR <= 96");

    constexpr auto b64 = ZeroRepackWmmaAttnD64::budget();
    constexpr auto b128 = ZeroRepackWmmaAttnD128::budget();
    constexpr auto b256 = ZeroRepackWmmaAttnD256::budget();

    check(b64.k_tiles == 4 && b64.repack_lds_bytes == 0 && b64.repack_copies == 0 &&
              b64.scratch_bytes == 0 && b64.estimated_vgpr <= 64,
          "budget D=64 contract");
    check(b128.k_tiles == 8 && b128.repack_lds_bytes == 0 && b128.repack_copies == 0 &&
              b128.scratch_bytes == 0 && b128.estimated_vgpr <= 64,
          "budget D=128 contract");
    check(b256.k_tiles == 16 && b256.repack_lds_bytes == 0 && b256.repack_copies == 0 &&
              b256.scratch_bytes == 0 && b256.estimated_vgpr <= 96,
          "budget D=256 contract");

    std::printf(
        "Budgets: D=64(Kt=%d VGPR=%d/64 SCR=%dB LDS=%dB copies=%d) "
        "D=128(Kt=%d VGPR=%d/64 SCR=%dB LDS=%dB copies=%d) "
        "D=256(Kt=%d VGPR=%d/96 SCR=%dB LDS=%dB copies=%d)\n",
        b64.k_tiles, b64.estimated_vgpr, b64.scratch_bytes, b64.repack_lds_bytes, b64.repack_copies,
        b128.k_tiles, b128.estimated_vgpr, b128.scratch_bytes, b128.repack_lds_bytes, b128.repack_copies,
        b256.k_tiles, b256.estimated_vgpr, b256.scratch_bytes, b256.repack_lds_bytes, b256.repack_copies);
}

void test_env_kill_switch_and_args() {
    unsetenv("STRATA_W10_ZERO_REPACK_WMMA_D128_256");
    check(env_enabled(), "env unset defaults to ON");

    setenv("STRATA_W10_ZERO_REPACK_WMMA_D128_256", "1", 1);
    check(env_enabled(), "env=1 is ON");

    setenv("STRATA_W10_ZERO_REPACK_WMMA_D128_256", "0", 1);
    check(!env_enabled(), "env=0 disables kernel");

    std::vector<float> q(64, 0.0f);
    std::vector<float> k(64, 0.0f);
    std::vector<float> v(64, 0.0f);
    std::vector<float> o(64, 0.0f);
    check(!ZeroRepackWmmaAttnD64::forward_f32(
              q.data(), k.data(), v.data(), o.data(), 1, 1, 1, 1, 0.125f, true),
          "forward_f32 returns false when killed");

    std::vector<uint16_t> qh(64, 0u);
    check(!ZeroRepackWmmaAttnD64::forward_strided_f16(
              qh.data(), 64, 64, qh.data(), 64, 64, qh.data(), 64, 64,
              o.data(), 64, 64, 1, 1, 1, 1, 0.125f, true),
          "forward_strided_f16 returns false when killed");

    unsetenv("STRATA_W10_ZERO_REPACK_WMMA_D128_256");
    check(!ZeroRepackWmmaAttnD128::forward_f32(
              nullptr, k.data(), v.data(), o.data(), 1, 1, 1, 1, 0.1f, true),
          "rejects null pointer");
    check(!ZeroRepackWmmaAttnD128::forward_f32(
              q.data(), k.data(), v.data(), o.data(), 1, 1, 5, 2, 0.1f, true),
          "rejects non-divisible GQA head count");
}

void test_v_perm_b32_and_f16_helpers() {
    // Pack low 16 bits of src1 with low 16 bits of src0 (0x05040100)
    check(rdna3_v_perm_b32(0xDEAD1234u, 0xBEEF5678u, 0x05040100u) == 0x12345678u,
          "v_perm_b32 halfword pack");
    // Reverse bytes from src1
    check(rdna3_v_perm_b32(0x00000000u, 0x11223344u, 0x00010203u) == 0x44332211u,
          "v_perm_b32 reverse bytes");
    // Constant 0x00 (0x0C) and 0xFF (0x0D) selectors
    check(rdna3_v_perm_b32(0xAAAAAAAAu, 0x55555555u, 0x0D0C0400u) == 0xFF00AA55u,
          "v_perm_b32 const 0x00/0xFF selectors");

    // f32 <-> f16 exact round-trip on exact dyadic values
    const std::array<float, 6> exact_vals = {0.0f, -0.0f, 1.0f, -2.5f, 0.125f, 16.0f};
    for (float x : exact_vals) {
        const float y = f16_bits_to_f32(f32_to_f16_bits(x));
        check(y == x, "f16 round-trip exact dyadic");
    }
}

template <int HEAD_DIM>
void test_parity_for_head_dim(uint32_t seed) {
    using Attn = ZeroRepackWmmaAttn<HEAD_DIM>;

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    constexpr int num_q_heads = 8;
    constexpr int num_kv_heads = 2;  // 4:1 GQA
    constexpr int q_len = 20;        // 1 full 16-row WMMA tile + 4-row tail
    constexpr int kv_len = 36;       // 2 full 16-col WMMA tiles + 4-col tail
    constexpr int q_pos_offset = kv_len - q_len;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

    // Add extra token pitch padding to exercise strided HBM indexing directly.
    constexpr int q_tok_stride = num_q_heads * HEAD_DIM + 7;
    constexpr int kv_tok_stride = num_kv_heads * HEAD_DIM + 5;
    constexpr int o_tok_stride = num_q_heads * HEAD_DIM + 3;

    std::vector<float> q_f32(static_cast<size_t>(q_len) * q_tok_stride, 0.0f);
    std::vector<float> k_f32(static_cast<size_t>(kv_len) * kv_tok_stride, 0.0f);
    std::vector<float> v_f32(static_cast<size_t>(kv_len) * kv_tok_stride, 0.0f);
    std::vector<float> out_f32(static_cast<size_t>(q_len) * o_tok_stride, 0.0f);
    std::vector<float> ref_f32(static_cast<size_t>(q_len) * o_tok_stride, 0.0f);

    std::vector<uint16_t> q_f16(q_f32.size(), 0u);
    std::vector<uint16_t> k_f16(k_f32.size(), 0u);
    std::vector<uint16_t> v_f16(v_f32.size(), 0u);
    std::vector<float> q_deq(q_f32.size(), 0.0f);
    std::vector<float> k_deq(k_f32.size(), 0.0f);
    std::vector<float> v_deq(v_f32.size(), 0.0f);
    std::vector<float> out_f16_path(out_f32.size(), 0.0f);
    std::vector<float> ref_f16_path(out_f32.size(), 0.0f);

    for (int qi = 0; qi < q_len; ++qi) {
        for (int h = 0; h < num_q_heads; ++h) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                const size_t idx = static_cast<size_t>(qi) * q_tok_stride +
                                   static_cast<size_t>(h) * HEAD_DIM + d;
                const float val = dist(rng);
                q_f32[idx] = val;
                q_f16[idx] = f32_to_f16_bits(val);
                q_deq[idx] = f16_bits_to_f32(q_f16[idx]);
            }
        }
    }
    for (int ki = 0; ki < kv_len; ++ki) {
        for (int h = 0; h < num_kv_heads; ++h) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                const size_t idx = static_cast<size_t>(ki) * kv_tok_stride +
                                   static_cast<size_t>(h) * HEAD_DIM + d;
                const float kv = dist(rng);
                const float vv = dist(rng);
                k_f32[idx] = kv;
                v_f32[idx] = vv;
                k_f16[idx] = f32_to_f16_bits(kv);
                v_f16[idx] = f32_to_f16_bits(vv);
                k_deq[idx] = f16_bits_to_f32(k_f16[idx]);
                v_deq[idx] = f16_bits_to_f32(v_f16[idx]);
            }
        }
    }

    auto max_err_over_valid = [&](const std::vector<float>& a, const std::vector<float>& b) {
        float max_err = 0.0f;
        for (int qi = 0; qi < q_len; ++qi) {
            for (int h = 0; h < num_q_heads; ++h) {
                for (int d = 0; d < HEAD_DIM; ++d) {
                    const size_t idx = static_cast<size_t>(qi) * o_tok_stride +
                                       static_cast<size_t>(h) * HEAD_DIM + d;
                    const float err = std::fabs(a[idx] - b[idx]);
                    if (err > max_err) {
                        max_err = err;
                    }
                }
            }
        }
        return max_err;
    };

    // 1) Causal strided FP32 path
    check(Attn::forward_strided_f32(
              q_f32.data(), q_tok_stride, HEAD_DIM,
              k_f32.data(), kv_tok_stride, HEAD_DIM,
              v_f32.data(), kv_tok_stride, HEAD_DIM,
              out_f32.data(), o_tok_stride, HEAD_DIM,
              q_len, kv_len, num_q_heads, num_kv_heads, scale, true, q_pos_offset),
          "forward_strided_f32 causal succeeded");
    ref_attention_f32(
        q_f32.data(), q_tok_stride, HEAD_DIM,
        k_f32.data(), kv_tok_stride, HEAD_DIM,
        v_f32.data(), kv_tok_stride, HEAD_DIM,
        ref_f32.data(), o_tok_stride, HEAD_DIM,
        q_len, kv_len, num_q_heads, num_kv_heads, HEAD_DIM, scale, true, q_pos_offset);
    const float err_f32_causal = max_err_over_valid(out_f32, ref_f32);
    check(err_f32_causal <= 1e-4f, "f32 causal max_abs_err <= 1e-4");

    // 2) Non-causal strided FP16 WMMA tile path (16x16 full tiles + tail)
    check(Attn::forward_strided_f16(
              q_f16.data(), q_tok_stride, HEAD_DIM,
              k_f16.data(), kv_tok_stride, HEAD_DIM,
              v_f16.data(), kv_tok_stride, HEAD_DIM,
              out_f16_path.data(), o_tok_stride, HEAD_DIM,
              q_len, kv_len, num_q_heads, num_kv_heads, scale, false, 0),
          "forward_strided_f16 non-causal succeeded");
    ref_attention_f32(
        q_deq.data(), q_tok_stride, HEAD_DIM,
        k_deq.data(), kv_tok_stride, HEAD_DIM,
        v_deq.data(), kv_tok_stride, HEAD_DIM,
        ref_f16_path.data(), o_tok_stride, HEAD_DIM,
        q_len, kv_len, num_q_heads, num_kv_heads, HEAD_DIM, scale, false, 0);
    const float err_f16_noncausal = max_err_over_valid(out_f16_path, ref_f16_path);
    check(err_f16_noncausal <= 1e-4f, "f16 non-causal max_abs_err <= 1e-4");

    // 3) Causal strided FP16 WMMA tile path with GQA + q_pos_offset
    check(Attn::forward_strided_f16(
              q_f16.data(), q_tok_stride, HEAD_DIM,
              k_f16.data(), kv_tok_stride, HEAD_DIM,
              v_f16.data(), kv_tok_stride, HEAD_DIM,
              out_f16_path.data(), o_tok_stride, HEAD_DIM,
              q_len, kv_len, num_q_heads, num_kv_heads, scale, true, q_pos_offset),
          "forward_strided_f16 causal succeeded");
    ref_attention_f32(
        q_deq.data(), q_tok_stride, HEAD_DIM,
        k_deq.data(), kv_tok_stride, HEAD_DIM,
        v_deq.data(), kv_tok_stride, HEAD_DIM,
        ref_f16_path.data(), o_tok_stride, HEAD_DIM,
        q_len, kv_len, num_q_heads, num_kv_heads, HEAD_DIM, scale, true, q_pos_offset);
    const float err_f16_causal = max_err_over_valid(out_f16_path, ref_f16_path);
    check(err_f16_causal <= 1e-4f, "f16 causal max_abs_err <= 1e-4");

    std::printf(
        "Parity D=%3d (K_tiles=%2d, GQA 8->2, Q=%d, KV=%d): "
        "f32_causal_max_err=%.3e f16_noncausal_max_err=%.3e f16_causal_max_err=%.3e\n",
        HEAD_DIM, Attn::kKTiles, q_len, kv_len,
        err_f32_causal, err_f16_noncausal, err_f16_causal);
}

}  // namespace

int main() {
    test_static_contracts();
    test_env_kill_switch_and_args();
    test_v_perm_b32_and_f16_helpers();
    test_parity_for_head_dim<64>(20261221u);
    test_parity_for_head_dim<128>(20261222u);
    test_parity_for_head_dim<256>(20261223u);

    std::printf("TOTAL: %d passed, %d failed\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
