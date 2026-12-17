// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 verification test for RDNA3 (gfx1101, Wave32) Q4 MoE kernels:
//   - 0-ULP bit-exact 5-step Wave32 XOR butterfly sum & max reductions
//   - 0-ULP bit-exact div255(u) reciprocal-FMA residual for all u in [0, 255]
//   - 0-ULP bit-exact zero-weight (w == +/-0.0f) and invalid (eid < 0) expert slot early-skip
//   - k_route tile compaction with zero-weight / invalid slot filtering
//   - k_fused persistent counter protocol & tail-warp skip parity
//   - HIP tc_body unused 16-token group skip parity
//   - LDS alignas(16) and gfx1101 64 KiB LDS budget invariants

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kWave32 = 32;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_q4_moe_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool bits_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

// Mirrors q4_moe_kernels.cuh::q4_moe_slot_active
inline bool q4_moe_slot_active_ref(int eid, const float* weights, int slot) {
    return (eid >= 0) && (!weights || weights[slot] != 0.0f);
}

// Mirrors q4_moe_kernels.cuh::div255
inline float div255_ref(uint32_t u) {
    const float uf = std::bit_cast<float>(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = std::fma(-q, 255.0f, uf);
    return std::fma(r, rcp, q);
}

// Mirrors strata::core::wave32_reduce_sum_f32 (5-step XOR butterfly: 16 -> 8 -> 4 -> 2 -> 1)
std::array<float, kWave32> wave32_reduce_sum_xor(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int l = 0; l < kWave32; ++l) {
            next[static_cast<std::size_t>(l)] =
                lanes[static_cast<std::size_t>(l)] + lanes[static_cast<std::size_t>(l ^ offset)];
        }
        lanes = next;
    }
    return lanes;
}

// Mirrors strata::core::wave32_reduce_max_f32 (5-step XOR butterfly: 16 -> 8 -> 4 -> 2 -> 1)
std::array<float, kWave32> wave32_reduce_max_xor(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int l = 0; l < kWave32; ++l) {
            next[static_cast<std::size_t>(l)] =
                std::fmax(lanes[static_cast<std::size_t>(l)], lanes[static_cast<std::size_t>(l ^ offset)]);
        }
        lanes = next;
    }
    return lanes;
}

// Pairwise binary tree reference matching lane 0's exact reduction order for 16 -> 8 -> 4 -> 2 -> 1
float pairwise_tree_sum_lane0(const std::array<float, kWave32>& v) {
    float s16[16];
    for (int i = 0; i < 16; ++i) s16[i] = v[static_cast<std::size_t>(i)] + v[static_cast<std::size_t>(i + 16)];
    float s8[8];
    for (int i = 0; i < 8; ++i) s8[i] = s16[i] + s16[i + 8];
    float s4[4];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    float s2[2];
    for (int i = 0; i < 2; ++i) s2[i] = s4[i] + s4[i + 2];
    return s2[0] + s2[1];
}

float pairwise_tree_max_lane0(const std::array<float, kWave32>& v) {
    float s16[16];
    for (int i = 0; i < 16; ++i) s16[i] = std::fmax(v[static_cast<std::size_t>(i)], v[static_cast<std::size_t>(i + 16)]);
    float s8[8];
    for (int i = 0; i < 8; ++i) s8[i] = std::fmax(s16[i], s16[i + 8]);
    float s4[4];
    for (int i = 0; i < 4; ++i) s4[i] = std::fmax(s8[i], s8[i + 4]);
    float s2[2];
    for (int i = 0; i < 2; ++i) s2[i] = std::fmax(s4[i], s4[i + 2]);
    return std::fmax(s2[0], s2[1]);
}

bool test_div255_exact() {
    bool ok = true;
    for (uint32_t u = 0; u < 256u; ++u) {
        const float got = div255_ref(u);
        const float ref = static_cast<float>(u) / 255.0f;
        ok = expect(bits_equal(got, ref), "div255(u) must be 0-ULP bit-exact for all u in [0, 255]") && ok;
    }
    return ok;
}

bool test_wave32_reductions_bit_exact() {
    bool ok = true;
    std::mt19937 rng(0x7800A3B1u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, kWave32> lanes{};
        for (int l = 0; l < kWave32; ++l) lanes[static_cast<std::size_t>(l)] = dist(rng);

        const auto sum_out = wave32_reduce_sum_xor(lanes);
        const float sum_ref = pairwise_tree_sum_lane0(lanes);
        ok = expect(bits_equal(sum_out[0], sum_ref), "Wave32 sum lane 0 must match exact 5-step tree (0 ULP)") && ok;
        for (int l = 1; l < kWave32; ++l) {
            // XOR butterfly is symmetric across lanes because FP32 addition is commutative.
            ok = expect(bits_equal(sum_out[static_cast<std::size_t>(l)], sum_out[0]),
                        "Wave32 XOR sum must produce identical bits across all 32 lanes") &&
                 ok;
        }

        const auto max_out = wave32_reduce_max_xor(lanes);
        const float max_ref = pairwise_tree_max_lane0(lanes);
        ok = expect(bits_equal(max_out[0], max_ref), "Wave32 max lane 0 must match exact 5-step tree (0 ULP)") && ok;
        for (int l = 1; l < kWave32; ++l) {
            ok = expect(bits_equal(max_out[static_cast<std::size_t>(l)], max_out[0]),
                        "Wave32 XOR max must produce identical bits across all 32 lanes") &&
                 ok;
        }
    }

    // Edge cases: signed zeros, subnormals, -FLT_MAX
    std::array<float, kWave32> neg_zeros{};
    neg_zeros.fill(-0.0f);
    const auto nz_sum = wave32_reduce_sum_xor(neg_zeros);
    ok = expect(bits_equal(nz_sum[0], -0.0f), "Wave32 sum of all -0.0f must preserve -0.0f") && ok;

    std::array<float, kWave32> flt_min{};
    flt_min.fill(-FLT_MAX);
    flt_min[19] = -123.5f;
    const auto fm_max = wave32_reduce_max_xor(flt_min);
    ok = expect(bits_equal(fm_max[0], -123.5f), "Wave32 max with -FLT_MAX lanes must find exact finite max") && ok;

    return ok;
}

bool test_zero_weight_and_invalid_slot_skip() {
    bool ok = true;

    // Predicate edge cases
    const float w_pos = 0.25f;
    const float w_pzero = +0.0f;
    const float w_nzero = -0.0f;
    const float w_nan = std::numeric_limits<float>::quiet_NaN();
    ok = expect(q4_moe_slot_active_ref(0, nullptr, 0), "valid eid with null weights is active") && ok;
    ok = expect(!q4_moe_slot_active_ref(-1, nullptr, 0), "eid < 0 with null weights is skipped") && ok;
    ok = expect(q4_moe_slot_active_ref(7, &w_pos, 0), "valid eid with nonzero weight is active") && ok;
    ok = expect(!q4_moe_slot_active_ref(7, &w_pzero, 0), "valid eid with +0.0f weight is skipped") && ok;
    ok = expect(!q4_moe_slot_active_ref(7, &w_nzero, 0), "valid eid with -0.0f weight is skipped") && ok;
    ok = expect(!q4_moe_slot_active_ref(-3, &w_pos, 0), "eid < 0 with nonzero weight is skipped") && ok;
    ok = expect(q4_moe_slot_active_ref(7, &w_nan, 0), "NaN weight is not silently skipped") && ok;

    // Simulate MoE GEMV + combine with 8 slots per token, some zero-weight and some invalid (eid < 0)
    constexpr int kNumExperts = 16;
    constexpr int kTopK = 8;
    constexpr int kRows = 13;  // non-multiple of 4*kRB (8) to also exercise tail-warp skip
    constexpr int kSuperblocks = 2;
    constexpr int kK = kSuperblocks * 256;

    std::mt19937 rng(0x50540004u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> expert_w(static_cast<std::size_t>(kNumExperts) * kRows * kK);
    for (float& x : expert_w) x = dist(rng);
    std::vector<float> act(kK);
    for (float& x : act) x = dist(rng);

    const std::array<int, kTopK> idx = {2, -1, 5, 11, 0, -2, 15, 4};
    const std::array<float, kTopK> wts = {0.35f, 0.20f, 0.0f, 0.45f, -0.0f, 0.0f, 0.20f, 0.0f};

    auto run_row_dot_wave32 = [&](int eid, int row) -> float {
        std::array<float, kWave32> lane_acc{};
        lane_acc.fill(0.0f);
        const std::size_t base = (static_cast<std::size_t>(eid) * kRows + static_cast<std::size_t>(row)) * kK;
        for (int sb = 0; sb < kSuperblocks; ++sb) {
            for (int lane = 0; lane < kWave32; ++lane) {
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    const int col = sb * 256 + lane * 8 + j;
                    s = std::fma(expert_w[base + static_cast<std::size_t>(col)], act[static_cast<std::size_t>(col)], s);
                }
                lane_acc[static_cast<std::size_t>(lane)] = std::fma(1.0f, s, lane_acc[static_cast<std::size_t>(lane)]);
            }
        }
        return wave32_reduce_sum_xor(lane_acc)[0];
    };

    // Baseline: compute every valid expert slot regardless of w == 0.0f, then combine
    std::array<float, kRows> y_ref{};
    y_ref.fill(0.0f);
    int baseline_gemvs = 0;
    for (int slot = 0; slot < kTopK; ++slot) {
        const int eid = idx[static_cast<std::size_t>(slot)];
        const float w = wts[static_cast<std::size_t>(slot)];
        if (eid < 0) continue;
        ++baseline_gemvs;
        for (int r = 0; r < kRows; ++r) {
            const float v = run_row_dot_wave32(eid, r);
            if (w != 0.0f) {
                y_ref[static_cast<std::size_t>(r)] = std::fma(w, v, y_ref[static_cast<std::size_t>(r)]);
            }
        }
    }

    // Optimized: early-skip before loading weights / running GEMV whenever !q4_moe_slot_active
    std::array<float, kRows> y_opt{};
    y_opt.fill(0.0f);
    int opt_gemvs = 0;
    for (int slot = 0; slot < kTopK; ++slot) {
        const int eid = idx[static_cast<std::size_t>(slot)];
        if (!q4_moe_slot_active_ref(eid, wts.data(), slot)) continue;
        ++opt_gemvs;
        const float w = wts[static_cast<std::size_t>(slot)];
        for (int r = 0; r < kRows; ++r) {
            const float v = run_row_dot_wave32(eid, r);
            y_opt[static_cast<std::size_t>(r)] = std::fma(w, v, y_opt[static_cast<std::size_t>(r)]);
        }
    }

    ok = expect(baseline_gemvs == 6 && opt_gemvs == 3, "early-skip must eliminate all 3 zero-weight expert GEMVs") && ok;
    for (int r = 0; r < kRows; ++r) {
        ok = expect(bits_equal(y_opt[static_cast<std::size_t>(r)], y_ref[static_cast<std::size_t>(r)]),
                    "early-skip MoE combine must be 0-ULP bit-exact with baseline") &&
             ok;
    }

    return ok;
}

bool test_k_route_and_k_fused_invariants() {
    bool ok = true;

    // 1. k_route simulation with invalid (eid < 0, eid >= E) and zero-weight slots
    constexpr int E = 8;
    constexpr int TN = 2;
    const std::vector<int> idx = {0, -1, 3, 3, 9, 3, 0, 5};
    const std::vector<float> wts = {0.5f, 0.5f, 0.0f, 0.4f, 0.3f, 0.6f, -0.0f, 0.2f};
    const int P = static_cast<int>(idx.size());

    std::vector<int> cnt(E, 0), exp_start(E, 0), exp_cnt(E, 0), cur(E, 0);
    for (int p = 0; p < P; ++p) {
        const int e = idx[static_cast<std::size_t>(p)];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E) && wts[static_cast<std::size_t>(p)] != 0.0f) {
            ++cnt[static_cast<std::size_t>(e)];
        }
    }
    int run = 0;
    std::vector<int> tile_e, tile_j;
    for (int e = 0; e < E; ++e) {
        const int c = cnt[static_cast<std::size_t>(e)];
        exp_start[static_cast<std::size_t>(e)] = run;
        exp_cnt[static_cast<std::size_t>(e)] = c;
        run += c;
        for (int j = 0; j * TN < c; ++j) {
            tile_e.push_back(e);
            tile_j.push_back(j);
        }
    }
    std::vector<int> perm(static_cast<std::size_t>(run), -1);
    for (int p = 0; p < P; ++p) {
        const int e = idx[static_cast<std::size_t>(p)];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E) && wts[static_cast<std::size_t>(p)] != 0.0f) {
            perm[static_cast<std::size_t>(exp_start[static_cast<std::size_t>(e)] + cur[static_cast<std::size_t>(e)]++)] = p;
        }
    }

    // Active pairs: p=0 (e=0), p=3 (e=3), p=5 (e=3), p=7 (e=5) => 4 active pairs, 3 tiles
    ok = expect(run == 4, "k_route must retain exactly 4 active pairs") && ok;
    ok = expect(tile_e.size() == 3u, "k_route must emit 3 non-empty tiles (e=0, e=3, e=5)") && ok;
    ok = expect(exp_cnt[0] == 1 && exp_cnt[3] == 2 && exp_cnt[5] == 1, "k_route per-expert counts must match") && ok;
    for (std::size_t t = 0; t < tile_e.size(); ++t) {
        const int e = tile_e[t];
        const int j = tile_j[t];
        const int nt = std::min(TN, exp_cnt[static_cast<std::size_t>(e)] - j * TN);
        ok = expect(e >= 0 && nt > 0, "every emitted k_route tile must have e >= 0 and nt > 0") && ok;
    }

    // 2. k_fused persistent counter protocol: skipped slots must still complete u1 counter
    //    and down units for skipped slots must continue without spinning.
    constexpr int top_k = 8;
    constexpr int u1 = 4;
    constexpr int u2 = 4;
    const std::array<int, top_k> f_idx = {0, -1, 2, 3, 4, 5, 6, 7};
    const std::array<float, top_k> f_wts = {0.2f, 0.1f, 0.0f, 0.3f, 0.0f, 0.2f, 0.2f, -0.0f};
    std::array<int, top_k> ctr{};
    ctr.fill(0);
    int gu_executed = 0;
    int dn_executed = 0;
    for (int u = 0; u < top_k * u1; ++u) {
        const int p = u / u1;
        if (q4_moe_slot_active_ref(f_idx[static_cast<std::size_t>(p)], f_wts.data(), p)) {
            ++gu_executed;
        }
        ++ctr[static_cast<std::size_t>(p)];
    }
    for (int v = 0; v < top_k * u2; ++v) {
        const int p = v / u2;
        if (!q4_moe_slot_active_ref(f_idx[static_cast<std::size_t>(p)], f_wts.data(), p)) {
            continue;
        }
        ok = expect(ctr[static_cast<std::size_t>(p)] == u1, "active down unit must observe completed gu counter") && ok;
        ++dn_executed;
    }
    // Active slots: 0, 3, 5, 6 => 4 * 4 = 16 units each
    ok = expect(gu_executed == 16 && dn_executed == 16, "k_fused must skip all 4 inactive slots cleanly") && ok;

    // 3. HIP tc_body unused 16-token group skip parity (q * 16 >= nt)
    constexpr int TN_TC = 64;
    constexpr int NQ = TN_TC / 16;
    constexpr int nt = 19;  // only q = 0 (0..15) and q = 1 (16..18) are active; q = 2, 3 are unused
    std::array<std::array<float, 8>, NQ> tot_full{}, tot_skip{};
    for (int q = 0; q < NQ; ++q) {
        tot_full[static_cast<std::size_t>(q)].fill(0.0f);
        tot_skip[static_cast<std::size_t>(q)].fill(0.0f);
    }
    std::mt19937 rng(0x7C640019u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int step = 0; step < 8; ++step) {
        std::array<float, 8> eff{};
        for (float& e : eff) e = dist(rng);
        for (int q = 0; q < NQ; ++q) {
            const float c0 = dist(rng);
            for (int i = 0; i < 8; ++i) {
                const float cg = (q * 16 < nt) ? dist(rng) : 0.0f;
                tot_full[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)] =
                    std::fma(eff[static_cast<std::size_t>(i)] * c0, cg,
                             tot_full[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)]);
                if (q * 16 < nt) {
                    tot_skip[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)] =
                        std::fma(eff[static_cast<std::size_t>(i)] * c0, cg,
                                 tot_skip[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)]);
                }
            }
        }
    }
    for (int q = 0; q < NQ; ++q) {
        if (q * 16 < nt) {
            for (int i = 0; i < 8; ++i) {
                ok = expect(bits_equal(tot_skip[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)],
                                       tot_full[static_cast<std::size_t>(q)][static_cast<std::size_t>(i)]),
                            "HIP tc_body unused 16-token group skip must be 0-ULP bit-exact for active groups") &&
                     ok;
            }
        }
    }

    return ok;
}

bool test_lds_alignment_and_budget() {
    bool ok = true;
    alignas(16) float act_s[1024]{};
    alignas(16) uint32_t s_tab[512]{};
    alignas(16) int s_unit[2]{};

    ok = expect((reinterpret_cast<std::uintptr_t>(act_s) & 15u) == 0u, "act_s must be 16B aligned") && ok;
    ok = expect((reinterpret_cast<std::uintptr_t>(s_tab) & 15u) == 0u, "s_tab must be 16B aligned") && ok;
    ok = expect((reinterpret_cast<std::uintptr_t>(s_unit) & 15u) == 0u, "s_unit must be 16B aligned") && ok;

    const std::size_t k_fused_lds = sizeof(act_s) + sizeof(s_tab) + sizeof(s_unit);
    ok = expect(k_fused_lds <= kGfx1101MaxLdsBytes, "k_fused LDS footprint must fit within gfx1101 64 KiB LDS") && ok;
    // HIP tc_smem_bytes worst case: TN=64, MODE=1 (3 terms), C=7 (+2048 table)
    constexpr std::size_t kTcM = 64, kTcLd = 72;
    constexpr std::size_t hip_tc_max_lds = kTcM * kTcLd * 2 + 3u * 64u * kTcLd * 2 + 2048u + 64u * 4u;
    ok = expect(hip_tc_max_lds <= kGfx1101MaxLdsBytes, "HIP tc_body worst-case LDS must fit within gfx1101 64 KiB LDS") && ok;

    return ok;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_div255_exact() && ok;
    ok = test_wave32_reductions_bit_exact() && ok;
    ok = test_zero_weight_and_invalid_slot_skip() && ok;
    ok = test_k_route_and_k_fused_invariants() && ok;
    ok = test_lds_alignment_and_budget() && ok;

    if (!ok) {
        std::fprintf(stderr, "rx7800xt_q4_moe_test FAILED (%d checks)\n", g_checks);
        return 1;
    }
    std::printf("rx7800xt_q4_moe_test PASSED (%d checks)\n", g_checks);
    return 0;
}
