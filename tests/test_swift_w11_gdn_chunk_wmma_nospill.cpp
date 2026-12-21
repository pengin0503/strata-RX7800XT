// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w11_gdn_chunk_wmma_nospill.cpp
// Host unit tests for engine/src/kernels/hip/swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp

#include "swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace strata::kernels::swift_w11_gdn_chunk_wmma_nospill;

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

void set_env_var(const char* key, const char* val) {
    if (val == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, val, 1);
    }
}

struct ScopedEnv {
    const char* key;
    bool had_old = false;
    std::string old_val;

    explicit ScopedEnv(const char* k) : key(k) {
        const char* cur = std::getenv(k);
        if (cur != nullptr) {
            had_old = true;
            old_val = cur;
        }
    }
    ~ScopedEnv() {
        set_env_var(key, had_old ? old_val.c_str() : nullptr);
    }
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return INFINITY;
    float mx = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

void test_env_gate() {
    ScopedEnv guard("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", nullptr);
    check(env_enabled(), "env gate unset -> default true");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", "");
    check(env_enabled(), "env gate empty -> true");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", "1");
    check(env_enabled(), "env gate '1' -> true");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", "true");
    check(env_enabled(), "env gate 'true' -> true");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", "0");
    check(!env_enabled(), "env gate '0' -> false");

    // Disabled gate must cause kernel entry to return false without modifying state.
    std::vector<float> state(16u * 16u, 0.25f);
    std::vector<float> y(16u * 16u, 0.0f);
    std::vector<float> q(16u * 16u, 0.1f);
    std::vector<float> k(16u * 16u, 0.1f);
    std::vector<float> v(16u * 16u, 0.1f);
    std::vector<float> g(16u, -0.05f);
    std::vector<float> b(16u, 0.2f);
    const bool ok = gdn_chunk_wmma_nospill_prefill(
        state.data(), y.data(), q.data(), k.data(), v.data(),
        g.data(), b.data(), 16, 16, 16, 1.0f, true);
    check(!ok, "kernel returns false when env gate is '0'");
    check(state[0] == 0.25f, "state untouched when env gate is '0'");

    set_env_var("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", nullptr);
    check(env_enabled(), "env gate restored -> true");
}

void test_budget_invariants() {
    static_assert(DefaultBudget::kScratchBytes == 0u, "SCR must be 0 B");
    static_assert(DefaultBudget::kLdsStride == 17, "LDS stride must be 17");
    static_assert(DefaultBudget::kStagingUnroll == 1, "staging unroll must be 1");
    static_assert(DefaultBudget::kReusesTmpDirectly, "must reuse s_tmp directly");
    static_assert(DefaultBudget::kVgprSavedNoDLoc == 8, "removes d_loc[8]");
    static_assert(DefaultBudget::kEstimatedVgprs <= 64, "VGPR <= 64");
    static_assert(DefaultBudget::kMinOccupancyWaves >= 3, "occupancy >= 3 waves/SIMD");
    static_assert(DefaultBudget::is_zero_spill(), "zero-spill invariant");

    static_assert(GdnChunkWmmaBudget<1>::is_zero_spill(), "NC=1 zero-spill");
    static_assert(GdnChunkWmmaBudget<4>::is_zero_spill(), "NC=4 zero-spill");

    check(DefaultBudget::kScratchBytes == 0u, "budget SCR == 0 B");
    check(DefaultBudget::kLdsTileBytes == 2u * 16u * 17u * sizeof(float),
          "budget s_tmp[2][16][17] == 2176 B");
    check(DefaultBudget::kEstimatedVgprs <= 64, "budget VGPR <= 64");
    check(DefaultBudget::kMinOccupancyWaves >= 3, "budget occupancy >= 3");

    std::printf("[INFO] Budget: SCR=%zu B, VGPR=%d, occ>=%d waves/SIMD, s_tmp[2][16][17]=%zu B (stride=%d)\n",
                DefaultBudget::kScratchBytes,
                DefaultBudget::kEstimatedVgprs,
                DefaultBudget::kMinOccupancyWaves,
                DefaultBudget::kLdsTileBytes,
                DefaultBudget::kLdsStride);
}

void test_lds_stride17_bank_conflict_free() {
    static_assert(PaddedLdsTmp<1>::verify_all_columns_bank_conflict_free(),
                  "NC=1 s_tmp[1][16][17] must be bank-conflict-free");
    static_assert(PaddedLdsTmp<2>::verify_all_columns_bank_conflict_free(),
                  "NC=2 s_tmp[2][16][17] must be bank-conflict-free");
    static_assert(PaddedLdsTmp<4>::verify_all_columns_bank_conflict_free(),
                  "NC=4 s_tmp[4][16][17] must be bank-conflict-free");

    // Exhaustive runtime check for NC=2: all 16 rows in each column hit 16 distinct banks mod 32.
    bool all_distinct = true;
    int max_banks_per_col_unpadded = 0;
    for (int slot = 0; slot < 2; ++slot) {
        for (int col = 0; col < kChunk; ++col) {
            std::uint32_t seen_padded = 0u;
            std::uint32_t seen_unpadded = 0u;
            int distinct_padded = 0;
            int distinct_unpadded = 0;
            for (int row = 0; row < kChunk; ++row) {
                const int b_pad = PaddedLdsTmp<2>::bank_index(slot, row, col);
                const std::uint32_t bit_p = std::uint32_t{1} << static_cast<unsigned>(b_pad);
                if ((seen_padded & bit_p) == 0u) {
                    seen_padded |= bit_p;
                    ++distinct_padded;
                }
                const int b_unpad = ((slot * kChunk + row) * 16 + col) % kLdsBanks;
                const std::uint32_t bit_u = std::uint32_t{1} << static_cast<unsigned>(b_unpad);
                if ((seen_unpadded & bit_u) == 0u) {
                    seen_unpadded |= bit_u;
                    ++distinct_unpadded;
                }
            }
            if (distinct_padded != kChunk) {
                all_distinct = false;
            }
            max_banks_per_col_unpadded = std::max(max_banks_per_col_unpadded, distinct_unpadded);
        }
    }

    check(all_distinct, "stride-17: all 16 rows per column hit 16 distinct banks mod 32");
    check(max_banks_per_col_unpadded == 2,
          "unpadded stride-16 hits only 2 distinct banks (8-way conflict per bank)");

    std::printf("[INFO] LDS bank check: stride=17 distinct_banks=16/16 (0 conflicts), unpadded stride=16 distinct_banks=%d/16\n",
                max_banks_per_col_unpadded);
}

void test_strictly_lower_tri_solve() {
    std::mt19937 rng(42u);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);

    constexpr int dk = 32;
    std::vector<float> q(kChunk * dk);
    std::vector<float> k(kChunk * dk);
    float sg[kChunk]{};
    float sb[kChunk]{};
    float run_g = 0.0f;
    for (int t = 0; t < kChunk; ++t) {
        run_g += -0.02f - 0.01f * static_cast<float>(t % 3);
        sg[t] = run_g;
        sb[t] = 0.15f + 0.05f * static_cast<float>(t % 4);
        for (int d = 0; d < dk; ++d) {
            q[t * dk + d] = dist(rng);
            k[t * dk + d] = dist(rng);
        }
    }

    float a_mat[kChunk][kChunk]{};
    float p_mat[kChunk][kChunk]{};
    float t_inv[kChunk][kChunk]{};
    build_strictly_lower_a_and_mqk(a_mat, p_mat, q.data(), k.data(), sg, sb, kChunk, dk);
    solve_unit_lower_tri_inv(t_inv, a_mat, kChunk);

    bool a_strict_lower = true;
    bool p_causal_lower = true;
    bool t_unit_lower = true;
    float max_inv_err = 0.0f;

    for (int r = 0; r < kChunk; ++r) {
        for (int c = 0; c < kChunk; ++c) {
            if (c >= r && a_mat[r][c] != 0.0f) a_strict_lower = false;
            if (c > r && p_mat[r][c] != 0.0f) p_causal_lower = false;
            if (c > r && t_inv[r][c] != 0.0f) t_unit_lower = false;
            if (c == r && t_inv[r][c] != 1.0f) t_unit_lower = false;

            float prod = 0.0f;
            for (int i = 0; i < kChunk; ++i) {
                const float ia = ((r == i) ? 1.0f : 0.0f) + a_mat[r][i];
                prod = std::fma(ia, t_inv[i][c], prod);
            }
            const float expected = (r == c) ? 1.0f : 0.0f;
            max_inv_err = std::max(max_inv_err, std::fabs(prod - expected));
        }
    }

    check(a_strict_lower, "A matrix is strictly lower-triangular");
    check(p_causal_lower, "P (mqk) matrix is causal lower-triangular");
    check(t_unit_lower, "T_inv is unit lower-triangular");
    check(max_inv_err <= 1e-6f, "solve (I+A)*T_inv == I within 1e-6");
    std::printf("[INFO] Lower-tri solve max |(I+A)*T_inv - I| = %.3e\n", max_inv_err);
}

void run_parity_case(int seq_len, int dk, int dv, std::uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f / std::sqrt(static_cast<float>(dk)));
    std::uniform_real_distribution<float> gate_dist(-0.08f, -0.005f);
    std::uniform_real_distribution<float> beta_dist(0.05f, 0.35f);

    std::vector<float> s0(static_cast<std::size_t>(dk) * dv);
    std::vector<float> q(static_cast<std::size_t>(seq_len) * dk);
    std::vector<float> k(static_cast<std::size_t>(seq_len) * dk);
    std::vector<float> v(static_cast<std::size_t>(seq_len) * dv);
    std::vector<float> gate(static_cast<std::size_t>(seq_len));
    std::vector<float> beta(static_cast<std::size_t>(seq_len));

    for (auto& x : s0) x = dist(rng) * 0.25f;
    for (auto& x : q) x = dist(rng);
    for (auto& x : k) x = dist(rng);
    for (auto& x : v) x = dist(rng);
    for (auto& x : gate) x = gate_dist(rng);
    for (auto& x : beta) x = beta_dist(rng);

    const float out_scale = 1.0f / std::sqrt(static_cast<float>(dv));

    // Sequential FP32 reference
    std::vector<float> s_ref = s0;
    std::vector<float> y_ref(static_cast<std::size_t>(seq_len) * dv, 0.0f);
    gdn_sequential_fp32_ref(
        s_ref.data(), y_ref.data(),
        q.data(), k.data(), v.data(),
        gate.data(), beta.data(),
        seq_len, dk, dv, out_scale);

    // Chunked GDN WMMA (FP32 operands)
    std::vector<float> s_fp32 = s0;
    std::vector<float> y_fp32(static_cast<std::size_t>(seq_len) * dv, 0.0f);
    const bool ok_fp32 = gdn_chunk_wmma_nospill_prefill<2>(
        s_fp32.data(), y_fp32.data(),
        q.data(), k.data(), v.data(),
        gate.data(), beta.data(),
        seq_len, dk, dv, out_scale, /*use_fp16_operands=*/false);

    // Chunked GDN WMMA (FP16 operands -> FP32 accumulate)
    std::vector<float> s_fp16 = s0;
    std::vector<float> y_fp16(static_cast<std::size_t>(seq_len) * dv, 0.0f);
    const bool ok_fp16 = gdn_chunk_wmma_nospill_prefill<2>(
        s_fp16.data(), y_fp16.data(),
        q.data(), k.data(), v.data(),
        gate.data(), beta.data(),
        seq_len, dk, dv, out_scale, /*use_fp16_operands=*/true);

    // Single-slot (NC=1) reuse parity check
    std::vector<float> s_nc1 = s0;
    std::vector<float> y_nc1(static_cast<std::size_t>(seq_len) * dv, 0.0f);
    const bool ok_nc1 = gdn_chunk_wmma_nospill_prefill<1>(
        s_nc1.data(), y_nc1.data(),
        q.data(), k.data(), v.data(),
        gate.data(), beta.data(),
        seq_len, dk, dv, out_scale, /*use_fp16_operands=*/false);

    const float err_y_fp32 = max_abs_diff(y_ref, y_fp32);
    const float err_s_fp32 = max_abs_diff(s_ref, s_fp32);
    const float err_y_fp16 = max_abs_diff(y_ref, y_fp16);
    const float err_s_fp16 = max_abs_diff(s_ref, s_fp16);
    const float err_y_nc1  = max_abs_diff(y_ref, y_nc1);

    std::printf("[INFO] Parity seq=%d dk=%d dv=%d | FP32: y=%.3e s=%.3e | FP16-op: y=%.3e s=%.3e | NC=1 FP32 y=%.3e\n",
                seq_len, dk, dv, err_y_fp32, err_s_fp32, err_y_fp16, err_s_fp16, err_y_nc1);

    check(ok_fp32 && ok_fp16 && ok_nc1, "chunked prefill returned true");
    check(err_y_fp32 <= 1e-5f, "FP32 y max_abs_err <= 1e-5");
    check(err_s_fp32 <= 1e-5f, "FP32 state max_abs_err <= 1e-5");
    check(err_y_fp16 <= 2e-3f, "FP16-op y max_abs_err <= 2e-3");
    check(err_s_fp16 <= 2e-3f, "FP16-op state max_abs_err <= 2e-3");
    check(err_y_nc1  <= 1e-5f, "NC=1 FP32 y max_abs_err <= 1e-5");
}

}  // namespace

int main() {
    test_env_gate();
    test_budget_invariants();
    test_lds_stride17_bank_conflict_free();
    test_strictly_lower_tri_solve();

    run_parity_case(64, 32, 32, 1001u);
    run_parity_case(128, 32, 32, 2002u);
    run_parity_case(64, 64, 64, 3003u);
    run_parity_case(128, 64, 64, 4004u);
    run_parity_case(37, 32, 32, 5005u);  // tail partial chunk

    std::printf("SUMMARY: passed=%d failed=%d\n", g_passed, g_failed);
    return (g_failed == 0) ? 0 : 1;
}
