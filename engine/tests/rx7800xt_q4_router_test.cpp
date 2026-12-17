// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 verification test for RDNA3 (gfx1101, Wave32) MoE router
// GEMV + softmax + single-pass in-register Top-K selection, tie-breaking,
// 0-ULP parity, and dedup-plan generation across E in {64, 128, 256, 512}
// and edge cases.

#include "q4_router.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using strata::q4lite::gpu::kRouterDedupMaxSlots;
using strata::q4lite::gpu::kRouterMaxExperts;
using strata::q4lite::gpu::kRouterMaxTokens;
using strata::q4lite::gpu::kRouterMaxTopK;
using strata::q4lite::gpu::kRouterWaveSize;
using strata::q4lite::gpu::router_fused_shape_ok;
using strata::q4lite::gpu::router_softmax_chunks;

constexpr int kWave32 = kRouterWaveSize;
static_assert(kWave32 == 32);

int g_checks = 0;

void check_or_die(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_q4_router_test FAIL: %s\n", msg);
        std::exit(1);
    }
}

bool bits_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

// ---------------------------------------------------------------------------
// Wave32 5-step butterfly register primitives (exact mirror of q4_router.cu)
// ---------------------------------------------------------------------------

std::array<float, kWave32> wave32_reduce_max(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int l = 0; l < kWave32; ++l) {
            next[static_cast<std::size_t>(l)] =
                std::fmax(lanes[static_cast<std::size_t>(l)],
                          lanes[static_cast<std::size_t>(l ^ offset)]);
        }
        lanes = next;
    }
    return lanes;
}

std::array<float, kWave32> wave32_reduce_sum(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next{};
        for (int l = 0; l < kWave32; ++l) {
            next[static_cast<std::size_t>(l)] =
                lanes[static_cast<std::size_t>(l)] +
                lanes[static_cast<std::size_t>(l ^ offset)];
        }
        lanes = next;
    }
    return lanes;
}

std::array<int, kWave32> wave32_reduce_min_i32(std::array<int, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<int, kWave32> next{};
        for (int l = 0; l < kWave32; ++l) {
            next[static_cast<std::size_t>(l)] =
                std::min(lanes[static_cast<std::size_t>(l)],
                         lanes[static_cast<std::size_t>(l ^ offset)]);
        }
        lanes = next;
    }
    return lanes;
}

void wave32_argmax(std::array<float, kWave32>& mv, std::array<int, kWave32>& mi) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next_v = mv;
        std::array<int, kWave32> next_i = mi;
        for (int l = 0; l < kWave32; ++l) {
            const int p = l ^ offset;
            const float ov = mv[static_cast<std::size_t>(p)];
            const int oi = mi[static_cast<std::size_t>(p)];
            const float cv = mv[static_cast<std::size_t>(l)];
            const int ci = mi[static_cast<std::size_t>(l)];
            if (ov > cv || (ov == cv && oi < ci)) {
                next_v[static_cast<std::size_t>(l)] = ov;
                next_i[static_cast<std::size_t>(l)] = oi;
            }
        }
        mv = next_v;
        mi = next_i;
    }
}

struct RouterOut {
    std::vector<int> idx;
    std::vector<float> w;
};

// ---------------------------------------------------------------------------
// Reference 1: Original multi-pass Wave32 wave_topk (pre-R50 baseline)
// ---------------------------------------------------------------------------
template <int MAX_CHUNKS>
RouterOut sim_router_multipass_ref(
    const std::vector<float>& logits, int E, int top_k, bool norm_topk) {
    std::array<std::array<float, MAX_CHUNKS>, kWave32> p{};
    std::array<float, kWave32> m_lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        float m = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const int e = i * 32 + lane;
            const float lv = (e < E) ? logits[static_cast<std::size_t>(e)]
                                     : -std::numeric_limits<float>::infinity();
            p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = lv;
            m = std::fmax(m, lv);
        }
        m_lanes[static_cast<std::size_t>(lane)] = m;
    }
    m_lanes = wave32_reduce_max(m_lanes);

    std::array<float, kWave32> sum_lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        const float m = m_lanes[static_cast<std::size_t>(lane)];
        float ssum = 0.0f;
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const int e = i * 32 + lane;
            const float lv = p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)];
            const float ev = (e < E && std::isfinite(lv) && std::isfinite(m))
                                 ? std::exp(lv - m)
                                 : 0.0f;
            p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = ev;
            ssum += ev;
        }
        sum_lanes[static_cast<std::size_t>(lane)] = ssum;
    }
    sum_lanes = wave32_reduce_sum(sum_lanes);

    for (int lane = 0; lane < kWave32; ++lane) {
        const float ssum = sum_lanes[static_cast<std::size_t>(lane)];
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const float pv = (ssum > 0.0f && std::isfinite(ssum))
                                 ? (p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] / ssum)
                                 : 0.0f;
            p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] =
                std::isfinite(pv) ? pv : 0.0f;
        }
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            if (32 * i + lane >= E) {
                p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = -1.0f;
            }
        }
    }

    std::array<float, kWave32> sum{};
    std::array<float, kWave32> weight{};
    std::array<int, kWave32> id{};
    for (int k = 0; k < top_k; ++k) {
        std::array<float, kWave32> local_max{};
        for (int lane = 0; lane < kWave32; ++lane) {
            float local = p[static_cast<std::size_t>(lane)][0];
            for (int i = 1; i < MAX_CHUNKS; ++i) {
                local = std::fmax(local, p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)]);
            }
            local_max[static_cast<std::size_t>(lane)] = local;
        }
        const auto best_lanes = wave32_reduce_max(local_max);

        std::array<int, kWave32> winner_lanes{};
        for (int lane = 0; lane < kWave32; ++lane) {
            int winner = 0x7fffffff;
            for (int i = MAX_CHUNKS - 1; i >= 0; --i) {
                if (p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] ==
                    best_lanes[static_cast<std::size_t>(lane)]) {
                    winner = 32 * i + lane;
                }
            }
            winner_lanes[static_cast<std::size_t>(lane)] = winner;
        }
        winner_lanes = wave32_reduce_min_i32(winner_lanes);

        for (int lane = 0; lane < kWave32; ++lane) {
            float best = best_lanes[static_cast<std::size_t>(lane)];
            int winner = winner_lanes[static_cast<std::size_t>(lane)];
            if (best < 0.0f || winner >= E) {
                winner = 0;
                best = 0.0f;
            }
            if (lane == k) {
                id[static_cast<std::size_t>(lane)] = winner;
                weight[static_cast<std::size_t>(lane)] = best;
            }
            sum[static_cast<std::size_t>(lane)] += best;
            for (int i = 0; i < MAX_CHUNKS; ++i) {
                if (32 * i + lane == winner) {
                    p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = -1.0f;
                }
            }
        }
    }

    RouterOut out;
    out.idx.resize(static_cast<std::size_t>(top_k));
    out.w.resize(static_cast<std::size_t>(top_k));
    for (int lane = 0; lane < top_k; ++lane) {
        const float s = sum[static_cast<std::size_t>(lane)];
        const float wt = weight[static_cast<std::size_t>(lane)];
        out.idx[static_cast<std::size_t>(lane)] = id[static_cast<std::size_t>(lane)];
        out.w[static_cast<std::size_t>(lane)] =
            (norm_topk && s > 0.0f && std::isfinite(s)) ? (wt / s) : wt;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Optimized: R50 Wave32 router_softmax_topk_warp + wave_topk_inreg<MAX_CHUNKS>
// Exact mirror of engine/src/q4lite/q4_router.cu
// ---------------------------------------------------------------------------
template <int MAX_CHUNKS>
RouterOut sim_router_wave32_opt(
    const std::vector<float>& logits, int E, int top_k, bool norm_topk) {
    std::array<std::array<float, MAX_CHUNKS>, kWave32> p{};
    std::array<float, kWave32> m_lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        float m = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const int e = (i << 5) + lane;
            const float lv = (e < E) ? logits[static_cast<std::size_t>(e)]
                                     : -std::numeric_limits<float>::infinity();
            p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = lv;
            m = std::fmax(m, lv);
        }
        m_lanes[static_cast<std::size_t>(lane)] = m;
    }
    m_lanes = wave32_reduce_max(m_lanes);

    std::array<float, kWave32> sum_lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        const float m = m_lanes[static_cast<std::size_t>(lane)];
        float ssum = 0.0f;
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const int e = (i << 5) + lane;
            const float lv = p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)];
            const float ev = (e < E && std::isfinite(lv) && std::isfinite(m))
                                 ? std::exp(lv - m)
                                 : 0.0f;
            p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = ev;
            ssum += ev;
        }
        sum_lanes[static_cast<std::size_t>(lane)] = ssum;
    }
    sum_lanes = wave32_reduce_sum(sum_lanes);

    // Fused normalize + out-of-range mask-out
    for (int lane = 0; lane < kWave32; ++lane) {
        const float ssum = sum_lanes[static_cast<std::size_t>(lane)];
        const bool valid_sum = (ssum > 0.0f && std::isfinite(ssum));
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            if ((i << 5) + lane < E) {
                const float pv = valid_sum
                                     ? (p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] / ssum)
                                     : 0.0f;
                p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] =
                    std::isfinite(pv) ? pv : 0.0f;
            } else {
                p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = -1.0f;
            }
        }
    }

    // Single-pass in-register Wave32 Top-K selection
    std::array<float, kWave32> sum{};
    std::array<float, kWave32> weight{};
    std::array<int, kWave32> id{};
    for (int k = 0; k < top_k; ++k) {
        std::array<float, kWave32> bv{};
        std::array<int, kWave32> bi{};
        for (int lane = 0; lane < kWave32; ++lane) {
            float v_best = -1.0f;
            int i_best = 0x7fffffff;
            for (int i = 0; i < MAX_CHUNKS; ++i) {
                const float v = p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)];
                if (v > v_best) {
                    v_best = v;
                    i_best = (i << 5) + lane;
                }
            }
            bv[static_cast<std::size_t>(lane)] = v_best;
            bi[static_cast<std::size_t>(lane)] = i_best;
        }
        wave32_argmax(bv, bi);
        for (int lane = 0; lane < kWave32; ++lane) {
            float v_win = bv[static_cast<std::size_t>(lane)];
            int i_win = bi[static_cast<std::size_t>(lane)];
            if (v_win < 0.0f || i_win >= E) {
                i_win = 0;
                v_win = 0.0f;
            }
            if (lane == k) {
                id[static_cast<std::size_t>(lane)] = i_win;
                weight[static_cast<std::size_t>(lane)] = v_win;
            }
            sum[static_cast<std::size_t>(lane)] += v_win;
            if (k + 1 < top_k && (i_win & 31) == lane) {
                const int chunk = i_win >> 5;
                for (int i = 0; i < MAX_CHUNKS; ++i) {
                    if (i == chunk) {
                        p[static_cast<std::size_t>(lane)][static_cast<std::size_t>(i)] = -1.0f;
                    }
                }
            }
        }
    }

    RouterOut out;
    out.idx.resize(static_cast<std::size_t>(top_k));
    out.w.resize(static_cast<std::size_t>(top_k));
    for (int lane = 0; lane < top_k; ++lane) {
        const float s = sum[static_cast<std::size_t>(lane)];
        const float wt = weight[static_cast<std::size_t>(lane)];
        out.idx[static_cast<std::size_t>(lane)] = id[static_cast<std::size_t>(lane)];
        out.w[static_cast<std::size_t>(lane)] =
            (norm_topk && s > 0.0f && std::isfinite(s)) ? (wt / s) : wt;
    }
    return out;
}

RouterOut dispatch_opt(const std::vector<float>& logits, int E, int top_k, bool norm_topk) {
    const int chunks = router_softmax_chunks(E);
    if (chunks <= 2) return sim_router_wave32_opt<2>(logits, E, top_k, norm_topk);
    if (chunks <= 4) return sim_router_wave32_opt<4>(logits, E, top_k, norm_topk);
    if (chunks <= 8) return sim_router_wave32_opt<8>(logits, E, top_k, norm_topk);
    return sim_router_wave32_opt<16>(logits, E, top_k, norm_topk);
}

RouterOut dispatch_ref(const std::vector<float>& logits, int E, int top_k, bool norm_topk) {
    const int chunks = router_softmax_chunks(E);
    if (chunks <= 2) return sim_router_multipass_ref<2>(logits, E, top_k, norm_topk);
    if (chunks <= 4) return sim_router_multipass_ref<4>(logits, E, top_k, norm_topk);
    if (chunks <= 8) return sim_router_multipass_ref<8>(logits, E, top_k, norm_topk);
    return sim_router_multipass_ref<16>(logits, E, top_k, norm_topk);
}

void verify_bit_exact_pair(
    const std::vector<float>& logits, int E, int top_k, bool norm_topk, const char* label) {
    const RouterOut opt = dispatch_opt(logits, E, top_k, norm_topk);
    const RouterOut ref = dispatch_ref(logits, E, top_k, norm_topk);
    check_or_die(opt.idx.size() == ref.idx.size(), label);
    check_or_die(opt.w.size() == ref.w.size(), label);
    for (int k = 0; k < top_k; ++k) {
        const auto uk = static_cast<std::size_t>(k);
        if (opt.idx[uk] != ref.idx[uk] || !bits_equal(opt.w[uk], ref.w[uk])) {
            std::fprintf(stderr,
                "FAIL [%s] E=%d top_k=%d norm=%d rank=%d: opt=(%d, %.9g [0x%08x]) ref=(%d, %.9g [0x%08x])\n",
                label, E, top_k, norm_topk ? 1 : 0, k,
                opt.idx[uk], opt.w[uk], std::bit_cast<uint32_t>(opt.w[uk]),
                ref.idx[uk], ref.w[uk], std::bit_cast<uint32_t>(ref.w[uk]));
            std::exit(1);
        }
        // Monotonic non-increasing weights, and lowest index on equal weights when rank < E
        if (k > 0) {
            const float prev_w = opt.w[uk - 1];
            const float cur_w = opt.w[uk];
            check_or_die(prev_w >= cur_w, "weights must be non-increasing");
            if (k < E && prev_w == cur_w) {
                check_or_die(opt.idx[uk - 1] < opt.idx[uk], "tied experts must be ordered by lowest ID");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test 1: Header shape predicates & chunk tier dispatch
// ---------------------------------------------------------------------------
void test_shape_and_chunk_helpers() {
    for (int E : {8, 24, 64, 128, 256, 512}) {
        check_or_die(router_fused_shape_ok(E, 128, 8, 1), "valid shape must pass");
        check_or_die(router_fused_shape_ok(E, 2048, 16, 16), "valid max shape must pass");
    }
    check_or_die(!router_fused_shape_ok(0, 128, 8, 1), "E=0 rejected");
    check_or_die(!router_fused_shape_ok(7, 128, 8, 1), "E%8!=0 rejected");
    check_or_die(!router_fused_shape_ok(520, 128, 8, 1), "E>512 rejected");
    check_or_die(!router_fused_shape_ok(64, 0, 8, 1), "D=0 rejected");
    check_or_die(!router_fused_shape_ok(64, 64, 8, 1), "D%128!=0 rejected");
    check_or_die(!router_fused_shape_ok(64, 128, 0, 1), "top_k=0 rejected");
    check_or_die(!router_fused_shape_ok(64, 128, 17, 1), "top_k>16 rejected");
    check_or_die(!router_fused_shape_ok(64, 128, 8, 0), "N=0 rejected");
    check_or_die(!router_fused_shape_ok(64, 128, 8, 17), "N>16 rejected");

    check_or_die(router_softmax_chunks(8) == 2, "E=8 -> 2 chunks");
    check_or_die(router_softmax_chunks(64) == 2, "E=64 -> 2 chunks");
    check_or_die(router_softmax_chunks(72) == 4, "E=72 -> 4 chunks");
    check_or_die(router_softmax_chunks(128) == 4, "E=128 -> 4 chunks");
    check_or_die(router_softmax_chunks(136) == 8, "E=136 -> 8 chunks");
    check_or_die(router_softmax_chunks(256) == 8, "E=256 -> 8 chunks");
    check_or_die(router_softmax_chunks(264) == 16, "E=264 -> 16 chunks");
    check_or_die(router_softmax_chunks(512) == 16, "E=512 -> 16 chunks");

    std::printf("[PASS] shape predicates & Wave32 chunk-tier dispatch (E=8..512)\n");
}

// ---------------------------------------------------------------------------
// Test 2: Randomized expert counts (64, 128, 256, 512 + non-pow2 multiples of 8)
// ---------------------------------------------------------------------------
void test_randomized_expert_counts() {
    std::mt19937 rng(0x50557800u);
    const std::array<int, 10> expert_counts = {24, 40, 64, 96, 128, 160, 256, 320, 480, 512};
    const std::array<int, 6> topk_vals = {1, 2, 4, 8, 12, 16};

    int total_cases = 0;
    for (int E : expert_counts) {
        std::vector<float> logits(static_cast<std::size_t>(E));
        for (int dist_kind = 0; dist_kind < 5; ++dist_kind) {
            for (int trial = 0; trial < 8; ++trial) {
                if (dist_kind == 0) {
                    std::uniform_real_distribution<float> d(-16.0f, 16.0f);
                    for (float& v : logits) v = d(rng);
                } else if (dist_kind == 1) {
                    // Narrow range stressing close probabilities
                    std::uniform_real_distribution<float> d(-0.05f, 0.05f);
                    for (float& v : logits) v = d(rng);
                } else if (dist_kind == 2) {
                    // Quantized logits creating heavy multi-way ties across lanes & chunks
                    std::uniform_int_distribution<int> d(-4, 4);
                    for (float& v : logits) v = static_cast<float>(d(rng)) * 0.5f;
                } else if (dist_kind == 3) {
                    // Large positive shift (overflow safety)
                    std::uniform_real_distribution<float> d(80.0f, 120.0f);
                    for (float& v : logits) v = d(rng);
                } else {
                    // Deep negative shift (underflow safety)
                    std::uniform_real_distribution<float> d(-120.0f, -80.0f);
                    for (float& v : logits) v = d(rng);
                }
                for (int top_k : topk_vals) {
                    for (bool norm_topk : {false, true}) {
                        verify_bit_exact_pair(logits, E, top_k, norm_topk, "randomized");
                        ++total_cases;
                    }
                }
            }
        }
    }
    std::printf("[PASS] randomized 0-ULP Wave32 Top-K parity across E={24..512}: %d cases\n", total_cases);
}

// ---------------------------------------------------------------------------
// Test 3: Exact tie-breaking & numerical edge cases
// ---------------------------------------------------------------------------
void test_tie_breaking_and_edge_cases() {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // 3a. Straddling lane 31/0 boundary for E = 64, 128, 256, 512
    for (int E : {64, 128, 256, 512}) {
        const int start = (E >= 128) ? (E - 34) : 30;
        const int tied = 11;
        std::vector<float> logits(static_cast<std::size_t>(E), -50.0f);
        for (int i = start; i < start + tied && i < E; ++i) {
            logits[static_cast<std::size_t>(i)] = 200.0f;
        }
        const int K = 8;
        verify_bit_exact_pair(logits, E, K, true, "boundary_tie_norm");
        verify_bit_exact_pair(logits, E, K, false, "boundary_tie_raw");
        const RouterOut out = dispatch_opt(logits, E, K, true);
        const float prob = 1.0f / static_cast<float>(tied);
        float sum = 0.0f;
        for (int r = 0; r < K; ++r) sum += prob;
        const float expected_w = prob / sum;
        for (int r = 0; r < K; ++r) {
            check_or_die(out.idx[static_cast<std::size_t>(r)] == start + r, "boundary tie ID order");
            check_or_die(bits_equal(out.w[static_cast<std::size_t>(r)], expected_w), "boundary tie weight 0-ULP");
        }
    }

    // 3b. Within-lane ties (all tied leaders share lane 5 across chunks 0..15)
    for (int E : {64, 128, 256, 512}) {
        std::vector<float> logits(static_cast<std::size_t>(E), -100.0f);
        std::vector<int> expected_ids;
        for (int e = 5; e < E; e += 32) {
            logits[static_cast<std::size_t>(e)] = 10.0f;
            expected_ids.push_back(e);
        }
        const int K = std::min(static_cast<int>(expected_ids.size()), 16);
        verify_bit_exact_pair(logits, E, K, true, "within_lane_tie");
        const RouterOut out = dispatch_opt(logits, E, K, true);
        for (int r = 0; r < K; ++r) {
            check_or_die(out.idx[static_cast<std::size_t>(r)] == expected_ids[static_cast<std::size_t>(r)],
                         "within-lane tie must pick ascending chunk order");
        }
    }

    // 3c. Degenerate uniform / non-finite / underflow / top_k > E cases
    for (int E : {8, 64, 128, 256, 512}) {
        for (float fill : {0.0f, -0.0f, 100.0f, -100.0f, -inf, inf, qnan}) {
            std::vector<float> logits(static_cast<std::size_t>(E), fill);
            for (int K : {1, 8, 16}) {
                for (bool norm : {false, true}) {
                    verify_bit_exact_pair(logits, E, K, norm, "uniform_or_nonfinite");
                    const RouterOut out = dispatch_opt(logits, E, K, norm);
                    for (int r = 0; r < K; ++r) {
                        const int expected_id = (r < E) ? r : 0;
                        check_or_die(out.idx[static_cast<std::size_t>(r)] == expected_id,
                                     "degenerate tie must pick 0,1,2... (and 0 for r>=E)");
                    }
                }
            }
        }

        // Mixed -inf and finite
        std::vector<float> mixed_inf(static_cast<std::size_t>(E), -inf);
        mixed_inf[static_cast<std::size_t>(E - 1)] = 3.0f;
        mixed_inf[static_cast<std::size_t>(E / 2)] = 3.0f;
        mixed_inf[0] = 1.0f;
        verify_bit_exact_pair(mixed_inf, E, 8, true, "mixed_neg_inf");
        const RouterOut out_mi = dispatch_opt(mixed_inf, E, 8, true);
        check_or_die(out_mi.idx[0] == E / 2, "mixed -inf tie leader 0");
        check_or_die(out_mi.idx[1] == E - 1, "mixed -inf tie leader 1");
        check_or_die(out_mi.idx[2] == 0, "mixed -inf 3rd leader");

        // Mixed NaN and finite
        std::vector<float> mixed_nan(static_cast<std::size_t>(E), 0.0f);
        mixed_nan[0] = qnan;
        mixed_nan[static_cast<std::size_t>(E - 1)] = qnan;
        mixed_nan[7] = 5.0f;
        verify_bit_exact_pair(mixed_nan, E, 8, true, "mixed_nan");
        const RouterOut out_mn = dispatch_opt(mixed_nan, E, 8, true);
        check_or_die(out_mn.idx[0] == 7, "mixed NaN finite leader must win");
    }

    std::printf("[PASS] tie-breaking & numerical edge cases (-inf, +inf, NaN, top_k>E, lane/chunk ties)\n");
}

// ---------------------------------------------------------------------------
// Test 4: GEMV row_dot (FP32 4-chunk staged + BF16 uint2 bit-shift unpack)
// ---------------------------------------------------------------------------
inline float bf16_to_f32(uint16_t h) {
    return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

inline uint16_t f32_to_bf16_trunc(float f) {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
}

float sim_row_dot_f32_wave32(const float* w, const float* x, int D, bool staged_4chunk) {
    std::array<float, kWave32> lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        float acc = 0.0f;
        if (staged_4chunk && (D & 511) == 0) {
            const int n_chunks = D >> 7;
            for (int base = 0; base < n_chunks; base += 4) {
                for (int k = 0; k < 4; ++k) {
                    const int idx4 = lane + 32 * (base + k);
                    const int o = idx4 * 4;
                    acc += w[o + 0] * x[o + 0] + w[o + 1] * x[o + 1] +
                           w[o + 2] * x[o + 2] + w[o + 3] * x[o + 3];
                }
            }
        } else {
            for (int i = lane; i < (D >> 2); i += 32) {
                const int o = i * 4;
                acc += w[o + 0] * x[o + 0] + w[o + 1] * x[o + 1] +
                       w[o + 2] * x[o + 2] + w[o + 3] * x[o + 3];
            }
        }
        lanes[static_cast<std::size_t>(lane)] = acc;
    }
    return wave32_reduce_sum(lanes)[0];
}

float sim_row_dot_bf16_wave32(const uint16_t* w, const float* x, int D) {
    std::array<float, kWave32> lanes{};
    for (int lane = 0; lane < kWave32; ++lane) {
        float acc = 0.0f;
        for (int i = lane; i < (D >> 2); i += 32) {
            const int o = i * 4;
            const uint32_t ax = static_cast<uint32_t>(w[o + 0]) | (static_cast<uint32_t>(w[o + 1]) << 16);
            const uint32_t ay = static_cast<uint32_t>(w[o + 2]) | (static_cast<uint32_t>(w[o + 3]) << 16);
            const float w0 = std::bit_cast<float>((ax & 0xFFFFu) << 16);
            const float w1 = std::bit_cast<float>(ax & 0xFFFF0000u);
            const float w2 = std::bit_cast<float>((ay & 0xFFFFu) << 16);
            const float w3 = std::bit_cast<float>(ay & 0xFFFF0000u);
            acc += w0 * x[o + 0] + w1 * x[o + 1] + w2 * x[o + 2] + w3 * x[o + 3];
        }
        lanes[static_cast<std::size_t>(lane)] = acc;
    }
    return wave32_reduce_sum(lanes)[0];
}

void test_gemv_and_end_to_end_router() {
    std::mt19937 rng(0xB16F32u);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    for (int D : {128, 512, 2048}) {
        std::vector<float> x(static_cast<std::size_t>(D));
        for (float& v : x) v = dist(rng);

        for (int E : {64, 128, 256, 512}) {
            std::vector<float> gate_f32(static_cast<std::size_t>(E) * static_cast<std::size_t>(D));
            std::vector<uint16_t> gate_bf16(gate_f32.size());
            std::vector<float> gate_bf16_wide(gate_f32.size());
            for (std::size_t i = 0; i < gate_f32.size(); ++i) {
                const float v = dist(rng);
                gate_f32[i] = v;
                gate_bf16[i] = f32_to_bf16_trunc(v);
                gate_bf16_wide[i] = bf16_to_f32(gate_bf16[i]);
            }

            std::vector<float> logits_staged(static_cast<std::size_t>(E));
            std::vector<float> logits_plain(static_cast<std::size_t>(E));
            std::vector<float> logits_bf16(static_cast<std::size_t>(E));
            std::vector<float> logits_bf16_ref(static_cast<std::size_t>(E));
            for (int row = 0; row < E; ++row) {
                const auto off = static_cast<std::size_t>(row) * static_cast<std::size_t>(D);
                logits_staged[static_cast<std::size_t>(row)] =
                    sim_row_dot_f32_wave32(gate_f32.data() + off, x.data(), D, true);
                logits_plain[static_cast<std::size_t>(row)] =
                    sim_row_dot_f32_wave32(gate_f32.data() + off, x.data(), D, false);
                check_or_die(bits_equal(logits_staged[static_cast<std::size_t>(row)],
                                        logits_plain[static_cast<std::size_t>(row)]),
                             "4-chunk staged GEMV must be 0-ULP identical to plain loop");

                logits_bf16[static_cast<std::size_t>(row)] =
                    sim_row_dot_bf16_wave32(gate_bf16.data() + off, x.data(), D);
                logits_bf16_ref[static_cast<std::size_t>(row)] =
                    sim_row_dot_f32_wave32(gate_bf16_wide.data() + off, x.data(), D, true);
                check_or_die(bits_equal(logits_bf16[static_cast<std::size_t>(row)],
                                        logits_bf16_ref[static_cast<std::size_t>(row)]),
                             "BF16 unpack_bf16x4 GEMV must be 0-ULP identical to widened FP32");
            }

            verify_bit_exact_pair(logits_staged, E, 8, true, "e2e_f32");
            verify_bit_exact_pair(logits_bf16, E, 8, true, "e2e_bf16");
        }
    }
    std::printf("[PASS] GEMV (FP32 4-chunk staged & BF16 unpack) + end-to-end Wave32 routing 0-ULP parity\n");
}

// ---------------------------------------------------------------------------
// Test 5: Dedup plan single-wave Wave32 ballot+popc (M <= 32) vs 2-pass ref
// ---------------------------------------------------------------------------
struct alignas(16) DedupGroup {
    int32_t eid;
    uint8_t count;
    uint8_t pad;
    uint8_t slots[5];
    uint8_t toks[5];
};
static_assert(sizeof(DedupGroup) == 16 && alignof(DedupGroup) == 16);

std::vector<DedupGroup> sim_dedup_ballot(const std::vector<int32_t>& ids, int NT, int top_k) {
    const int M = std::min(NT * top_k, kRouterDedupMaxSlots);
    std::vector<DedupGroup> groups(static_cast<std::size_t>(M));
    uint32_t rep_mask = 0u;
    std::array<bool, 32> is_rep{};
    for (int tid = 0; tid < M; ++tid) {
        const int32_t my_eid = ids[static_cast<std::size_t>(tid)];
        bool rep = (my_eid >= 0);
        if (rep) {
            for (int j = 0; j < tid; ++j) {
                if (ids[static_cast<std::size_t>(j)] == my_eid) {
                    rep = false;
                    break;
                }
            }
        }
        is_rep[static_cast<std::size_t>(tid)] = rep;
        if (rep) rep_mask |= (1u << tid);
    }
    const int n_uniq = std::popcount(rep_mask);
    for (int tid = 0; tid < M; ++tid) {
        const int g = std::popcount(rep_mask & ((1u << tid) - 1u));
        if (is_rep[static_cast<std::size_t>(tid)]) {
            DedupGroup grp{};
            grp.eid = ids[static_cast<std::size_t>(tid)];
            uint8_t cnt = 0;
            for (int j = tid; j < M; ++j) {
                if (ids[static_cast<std::size_t>(j)] == grp.eid && cnt < 5) {
                    grp.slots[cnt] = static_cast<uint8_t>(j);
                    grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                    ++cnt;
                }
            }
            grp.count = cnt;
            groups[static_cast<std::size_t>(g)] = grp;
        }
        if (tid >= n_uniq) {
            DedupGroup empty{};
            empty.eid = -1;
            empty.count = 0;
            groups[static_cast<std::size_t>(tid)] = empty;
        }
    }
    return groups;
}

std::vector<DedupGroup> sim_dedup_twopass(const std::vector<int32_t>& ids, int NT, int top_k) {
    const int M = std::min(NT * top_k, kRouterDedupMaxSlots);
    std::vector<uint8_t> s_rep(static_cast<std::size_t>(M), 0);
    for (int tid = 0; tid < M; ++tid) {
        const int32_t my_eid = ids[static_cast<std::size_t>(tid)];
        bool rep = (my_eid >= 0);
        if (rep) {
            for (int j = 0; j < tid; ++j) {
                if (ids[static_cast<std::size_t>(j)] == my_eid) {
                    rep = false;
                    break;
                }
            }
        }
        s_rep[static_cast<std::size_t>(tid)] = rep ? 1 : 0;
    }
    std::vector<DedupGroup> groups(static_cast<std::size_t>(M));
    for (int tid = 0; tid < M; ++tid) {
        int n_uniq = 0, g = 0;
        for (int j = 0; j < M; ++j) {
            if (j < tid) g += s_rep[static_cast<std::size_t>(j)];
            n_uniq += s_rep[static_cast<std::size_t>(j)];
        }
        if (s_rep[static_cast<std::size_t>(tid)] != 0) {
            DedupGroup grp{};
            grp.eid = ids[static_cast<std::size_t>(tid)];
            uint8_t cnt = 0;
            for (int j = tid; j < M; ++j) {
                if (ids[static_cast<std::size_t>(j)] == grp.eid && cnt < 5) {
                    grp.slots[cnt] = static_cast<uint8_t>(j);
                    grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                    ++cnt;
                }
            }
            grp.count = cnt;
            groups[static_cast<std::size_t>(g)] = grp;
        }
        if (tid >= n_uniq) {
            DedupGroup empty{};
            empty.eid = -1;
            empty.count = 0;
            groups[static_cast<std::size_t>(tid)] = empty;
        }
    }
    return groups;
}

void test_dedup_plan() {
    std::mt19937 rng(0xDED095u);
    for (int NT : {2, 3, 4}) {
        for (int top_k : {4, 8}) {
            const int M = NT * top_k;
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<int32_t> ids(static_cast<std::size_t>(M));
                if (mode == 0) {
                    // All identical
                    std::fill(ids.begin(), ids.end(), 42);
                } else if (mode == 1) {
                    // All unique
                    for (int i = 0; i < M; ++i) ids[static_cast<std::size_t>(i)] = i * 7;
                } else {
                    // Random with duplicates
                    std::uniform_int_distribution<int32_t> d(0, 11);
                    for (int32_t& v : ids) v = d(rng);
                }
                const auto a = sim_dedup_ballot(ids, NT, top_k);
                const auto b = sim_dedup_twopass(ids, NT, top_k);
                check_or_die(a.size() == b.size(), "dedup size match");
                for (std::size_t i = 0; i < a.size(); ++i) {
                    check_or_die(std::memcmp(&a[i], &b[i], sizeof(DedupGroup)) == 0,
                                 "Wave32 ballot dedup plan must match 2-pass reference byte-for-byte");
                }
            }
        }
    }
    std::printf("[PASS] Wave32 ballot+popc dedup plan byte-exact parity (M <= 32)\n");
}

}  // namespace

int main() {
    test_shape_and_chunk_helpers();
    test_randomized_expert_counts();
    test_tie_breaking_and_edge_cases();
    test_gemv_and_end_to_end_router();
    test_dedup_plan();
    std::printf("ALL PASS: rx7800xt_q4_router_test (%d assertions)\n", g_checks);
    return 0;
}
