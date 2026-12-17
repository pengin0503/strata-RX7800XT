// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host C++20 verification test for RDNA3 (gfx1101, Wave32) QSA decode attention
// reductions, online-softmax chunking/merging, LDS 16B alignment invariants,
// and edge cases (-inf, masked tokens, non-multiple-of-32 lengths).

#include <algorithm>
#include <array>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kWave32 = 32;
constexpr int kChunk = 64;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

int g_checks = 0;

bool expect(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "rx7800xt_qsa_decode_attn_test FAIL: %s\n", msg);
        return false;
    }
    return true;
}

bool bits_equal(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}

// Mirrors qsa_decode_attn_kernels.cuh::safe_expf_fast (host equivalent using std::exp).
inline float safe_expf_host(float diff) {
    return std::isfinite(diff) ? std::exp(diff) : (diff > 0.0f ? FLT_MAX : 0.0f);
}

// Mirrors Wave32 5-step XOR butterfly reduction (16 -> 8 -> 4 -> 2 -> 1).
std::array<float, kWave32> sim_wave32_reduce_sum_xor(std::array<float, kWave32> lanes) {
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

// Mirrors Wave32 5-step __shfl_down_sync reduction (16 -> 8 -> 4 -> 2 -> 1).
float sim_wave32_reduce_sum_down_lane0(std::array<float, kWave32> lanes) {
    for (int offset : {16, 8, 4, 2, 1}) {
        std::array<float, kWave32> next = lanes;
        for (int l = 0; l < kWave32; ++l) {
            const int src = l + offset;
            if (src < kWave32) {
                next[static_cast<std::size_t>(l)] =
                    lanes[static_cast<std::size_t>(l)] + lanes[static_cast<std::size_t>(src)];
            }
        }
        lanes = next;
    }
    return lanes[0];
}

// Mirrors qsa_decode_attn_chunk_math.inl LANE_CELL 5-bit-reversed online butterfly stack.
float sim_lane_cell_butterfly_stack(const std::array<float, kWave32>& lanes) {
    float st[5]{};
    for (int m = 0; m < 32; ++m) {
        const int l = ((m & 1) << 4) | ((m & 2) << 2) | (m & 4) | ((m & 8) >> 2) | ((m & 16) >> 4);
        float v = lanes[static_cast<std::size_t>(l)];
        if ((m & 1) != 0) v = st[0] + v;
        if ((m & 3) == 3) v = st[1] + v;
        if ((m & 7) == 7) v = st[2] + v;
        if ((m & 15) == 15) v = st[3] + v;
        if (m == 31) {
            return st[4] + v;
        } else if ((m & 1) == 0) {
            st[0] = v;
        } else if ((m & 3) == 1) {
            st[1] = v;
        } else if ((m & 7) == 3) {
            st[2] = v;
        } else if ((m & 15) == 7) {
            st[3] = v;
        } else {
            st[4] = v;
        }
    }
    return 0.0f;
}

// Mirrors Wave32 5-step XOR max reduction (16 -> 8 -> 4 -> 2 -> 1).
std::array<float, kWave32> sim_wave32_reduce_max_xor(std::array<float, kWave32> lanes) {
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

// Mirrors qsa_decode_attn_kernels.cuh::head_of_lane and reduce12.
inline int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

std::array<float, 16> sim_reduce12(const std::array<std::array<float, 16>, kWave32>& part) {
    std::array<std::array<float, 8>, kWave32> r8{};
    for (int l = 0; l < kWave32; ++l) {
        const bool hi = (l & 16) != 0;
        const int peer = l ^ 16;
        for (int i = 0; i < 8; ++i) {
            const float self_v = hi ? part[static_cast<std::size_t>(l)][static_cast<std::size_t>(i + 8)]
                                    : part[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)];
            const float peer_v = hi ? part[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i + 8)]
                                    : part[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i)];
            // Note: shfl_x<16>(hi ? part[i] : part[i + 8]) at lane l reads peer's (peer_hi ? part[i] : part[i + 8]).
            // Since peer_hi == !hi, peer supplies part[peer][hi ? i + 8 : i] == peer_v!
            r8[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = self_v + peer_v;
        }
    }
    std::array<std::array<float, 4>, kWave32> r4{};
    for (int l = 0; l < kWave32; ++l) {
        const bool hi = (l & 8) != 0;
        const int peer = l ^ 8;
        for (int i = 0; i < 4; ++i) {
            const float self_v = hi ? r8[static_cast<std::size_t>(l)][static_cast<std::size_t>(i + 4)]
                                    : r8[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)];
            const float peer_v = hi ? r8[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i + 4)]
                                    : r8[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i)];
            r4[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = self_v + peer_v;
        }
    }
    std::array<std::array<float, 2>, kWave32> r2{};
    for (int l = 0; l < kWave32; ++l) {
        const bool hi = (l & 4) != 0;
        const int peer = l ^ 4;
        for (int i = 0; i < 2; ++i) {
            const float self_v = hi ? r4[static_cast<std::size_t>(l)][static_cast<std::size_t>(i + 2)]
                                    : r4[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)];
            const float peer_v = hi ? r4[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i + 2)]
                                    : r4[static_cast<std::size_t>(peer)][static_cast<std::size_t>(i)];
            r2[static_cast<std::size_t>(l)][static_cast<std::size_t>(i)] = self_v + peer_v;
        }
    }
    std::array<float, kWave32> r1{};
    for (int l = 0; l < kWave32; ++l) {
        const bool hi2 = (l & 2) != 0;
        const int peer = l ^ 2;
        const float self_v = hi2 ? r2[static_cast<std::size_t>(l)][1] : r2[static_cast<std::size_t>(l)][0];
        const float peer_v = hi2 ? r2[static_cast<std::size_t>(peer)][1] : r2[static_cast<std::size_t>(peer)][0];
        r1[static_cast<std::size_t>(l)] = self_v + peer_v;
    }
    std::array<float, 16> out{};
    for (int l = 0; l < kWave32; ++l) {
        const float val = r1[static_cast<std::size_t>(l)] + r1[static_cast<std::size_t>(l ^ 1)];
        if ((l & 1) == 0) {
            out[static_cast<std::size_t>(head_of_lane(l))] = val;
        }
    }
    return out;
}

struct ChunkPartials {
    std::vector<float> part_m;    // [n_chunks]
    std::vector<float> part_l;    // [n_chunks]
    std::vector<float> part_acc;  // [n_chunks * hd]
};

// Simulates the chunk pass (Wave32 max + safe_expf + Wave32 down-sum + value fold)
// for a single query head over arbitrary head_dim and sequence length (including masked tokens).
ChunkPartials run_chunk_pass(const std::vector<float>& q,
                             const std::vector<float>& k_mat,
                             const std::vector<float>& v_mat,
                             const std::vector<uint8_t>& valid_mask,
                             const std::vector<float>& score_override,
                             int seq_len,
                             int hd,
                             float scale) {
    const int n_chunks = std::max(1, (seq_len + kChunk - 1) / kChunk);
    ChunkPartials cp;
    cp.part_m.assign(static_cast<std::size_t>(n_chunks), -FLT_MAX);
    cp.part_l.assign(static_cast<std::size_t>(n_chunks), 0.0f);
    cp.part_acc.assign(static_cast<std::size_t>(n_chunks) * static_cast<std::size_t>(hd), 0.0f);

    for (int ch = 0; ch < n_chunks; ++ch) {
        const int c0 = ch * kChunk;
        const int n_here = std::min(kChunk, seq_len - c0);
        if (n_here <= 0) {
            cp.part_m[static_cast<std::size_t>(ch)] = -FLT_MAX;
            cp.part_l[static_cast<std::size_t>(ch)] = 0.0f;
            continue;
        }

        std::array<float, kChunk> sp{};
        sp.fill(-FLT_MAX);
        for (int c = 0; c < n_here; ++c) {
            const int tok = c0 + c;
            if (!valid_mask[static_cast<std::size_t>(tok)]) {
                sp[static_cast<std::size_t>(c)] = -FLT_MAX;
                continue;
            }
            if (!score_override.empty()) {
                sp[static_cast<std::size_t>(c)] = score_override[static_cast<std::size_t>(tok)];
                continue;
            }
            // Partition hd across 32 Wave32 lanes, then 5-step Wave32 reduction.
            std::array<float, kWave32> lane_dots{};
            lane_dots.fill(0.0f);
            for (int d = 0; d < hd; ++d) {
                const int lane = d & 31;
                const float qv = q[static_cast<std::size_t>(d)];
                const float kv = k_mat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(hd) +
                                       static_cast<std::size_t>(d)];
                lane_dots[static_cast<std::size_t>(lane)] += qv * kv;
            }
            const float dot = sim_wave32_reduce_sum_down_lane0(lane_dots);
            sp[static_cast<std::size_t>(c)] = dot * scale;
        }

        // Wave32 max reduction across 64 cells (2 cells per lane).
        std::array<float, kWave32> pair_max{};
        for (int l = 0; l < kWave32; ++l) {
            pair_max[static_cast<std::size_t>(l)] =
                std::fmax(sp[static_cast<std::size_t>(l)], sp[static_cast<std::size_t>(l + 32)]);
        }
        const auto m_lanes = sim_wave32_reduce_max_xor(pair_max);
        const float m = m_lanes[0];

        std::array<float, kChunk> spt{};
        std::array<float, kWave32> lane_e{};
        for (int l = 0; l < kWave32; ++l) {
            const bool va = (l < n_here) && (valid_mask[static_cast<std::size_t>(c0 + l)] != 0);
            const bool vb = (l + 32 < n_here) && (valid_mask[static_cast<std::size_t>(c0 + l + 32)] != 0);
            const float ea = va ? safe_expf_host(sp[static_cast<std::size_t>(l)] - m) : 0.0f;
            const float eb = vb ? safe_expf_host(sp[static_cast<std::size_t>(l + 32)] - m) : 0.0f;
            spt[static_cast<std::size_t>(l)] = ea;
            spt[static_cast<std::size_t>(l + 32)] = eb;
            lane_e[static_cast<std::size_t>(l)] = ea + eb;
        }
        const float l_sum = sim_wave32_reduce_sum_down_lane0(lane_e);
        cp.part_m[static_cast<std::size_t>(ch)] = std::isfinite(m) ? m : -FLT_MAX;
        cp.part_l[static_cast<std::size_t>(ch)] = std::isfinite(l_sum) ? l_sum : 0.0f;

        // Value fold in ascending cell order (matching fold_cell fmaf order).
        for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int c = 0; c < n_here; ++c) {
                const int tok = c0 + c;
                if (!valid_mask[static_cast<std::size_t>(tok)]) continue;
                const float v = v_mat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(hd) +
                                      static_cast<std::size_t>(d)];
                acc = std::fmaf(spt[static_cast<std::size_t>(c)], v, acc);
            }
            cp.part_acc[static_cast<std::size_t>(ch) * static_cast<std::size_t>(hd) + static_cast<std::size_t>(d)] =
                acc;
        }
    }
    return cp;
}

// Mirrors attn_merge_kernel with cooperative 32-lane Wave32 max reduction.
std::vector<float> run_merge_v1_wave32(const ChunkPartials& cp, int n_chunks, int hd) {
    std::array<float, kWave32> lane_m{};
    lane_m.fill(-FLT_MAX);
    for (int l = 0; l < kWave32; ++l) {
        float ml = -FLT_MAX;
        for (int c = l; c < n_chunks; c += kWave32) {
            ml = std::fmax(ml, cp.part_m[static_cast<std::size_t>(c)]);
        }
        lane_m[static_cast<std::size_t>(l)] = ml;
    }
    const float M = sim_wave32_reduce_max_xor(lane_m)[0];

    std::vector<float> out(static_cast<std::size_t>(hd), 0.0f);
    for (int d = 0; d < hd; ++d) {
        float L = 0.0f;
        float acc = 0.0f;
        for (int c = 0; c < n_chunks; ++c) {
            const float m = cp.part_m[static_cast<std::size_t>(c)];
            if (m == -FLT_MAX || !std::isfinite(m)) continue;
            const float w = safe_expf_host(m - M);
            L = std::fmaf(cp.part_l[static_cast<std::size_t>(c)], w, L);
            acc = std::fmaf(
                cp.part_acc[static_cast<std::size_t>(c) * static_cast<std::size_t>(hd) + static_cast<std::size_t>(d)],
                w, acc);
        }
        out[static_cast<std::size_t>(d)] = (L > 0.0f && std::isfinite(L)) ? (acc / L) : 0.0f;
    }
    return out;
}

// Mirrors attn_merge_v2_kernel (64-thread cooperative Wave32 max + tiled U=4 float4 broadcast + optional owner fold).
std::vector<float> run_merge_v2(const ChunkPartials& cp, int n_chunks, int seq_len, int hd, bool owner) {
    constexpr int kMergeThreads = 64;
    constexpr int kU = 4;
    const int n_act = (seq_len > 0 && n_chunks > 0) ? std::min(n_chunks, (seq_len - 1) / kChunk + 1) : 0;

    std::array<float, kWave32> w0{};
    std::array<float, kWave32> w1{};
    for (int t = 0; t < kMergeThreads; ++t) {
        float m_loc = (t < n_act) ? cp.part_m[static_cast<std::size_t>(t)] : -FLT_MAX;
        for (int c = t + kMergeThreads; c < n_act; c += kMergeThreads) {
            m_loc = std::fmax(m_loc, cp.part_m[static_cast<std::size_t>(c)]);
        }
        if (t < 32) w0[static_cast<std::size_t>(t)] = m_loc;
        else w1[static_cast<std::size_t>(t - 32)] = m_loc;
    }
    const float M = std::fmax(sim_wave32_reduce_max_xor(w0)[0], sim_wave32_reduce_max_xor(w1)[0]);

    alignas(16) float sm_w[kMergeThreads]{};
    alignas(16) float sm_l[kMergeThreads]{};
    float L_owner = 0.0f;
    std::vector<float> L_per_d(static_cast<std::size_t>(hd), 0.0f);
    std::vector<float> acc_per_d(static_cast<std::size_t>(hd), 0.0f);

    for (int c0 = 0; c0 < n_act; c0 += kMergeThreads) {
        const int tile_n = std::min(kMergeThreads, n_act - c0);
        for (int t = 0; t < tile_n; ++t) {
            const float mc = cp.part_m[static_cast<std::size_t>(c0 + t)];
            const bool live = !(mc == -FLT_MAX) && std::isfinite(mc);
            sm_w[t] = live ? safe_expf_host(mc - M) : -1.0f;
            sm_l[t] = live ? cp.part_l[static_cast<std::size_t>(c0 + t)] : 0.0f;
        }
        const int k_full = tile_n - (tile_n % kU);
        for (int d = 0; d < hd; ++d) {
            float L = L_per_d[static_cast<std::size_t>(d)];
            float acc = acc_per_d[static_cast<std::size_t>(d)];
            for (int k = 0; k < k_full; k += kU) {
                for (int u = 0; u < kU; ++u) {
                    const float w = sm_w[k + u];
                    const bool live = (w >= 0.0f);
                    if (!owner && live) L = std::fmaf(sm_l[k + u], w, L);
                    const float a = cp.part_acc[static_cast<std::size_t>(c0 + k + u) * static_cast<std::size_t>(hd) +
                                                static_cast<std::size_t>(d)];
                    acc = live ? std::fmaf(a, w, acc) : acc;
                }
            }
            for (int k = k_full; k < tile_n; ++k) {
                const float w = sm_w[k];
                if (w >= 0.0f) {
                    if (!owner) L = std::fmaf(sm_l[k], w, L);
                    const float a = cp.part_acc[static_cast<std::size_t>(c0 + k) * static_cast<std::size_t>(hd) +
                                                static_cast<std::size_t>(d)];
                    acc = std::fmaf(a, w, acc);
                }
            }
            L_per_d[static_cast<std::size_t>(d)] = L;
            acc_per_d[static_cast<std::size_t>(d)] = acc;
        }
        if (owner) {
            for (int i = 0; i < tile_n; ++i) {
                if (sm_w[i] >= 0.0f) L_owner = std::fmaf(sm_l[i], sm_w[i], L_owner);
            }
        }
    }

    std::vector<float> out(static_cast<std::size_t>(hd), 0.0f);
    for (int d = 0; d < hd; ++d) {
        const float L = owner ? L_owner : L_per_d[static_cast<std::size_t>(d)];
        const bool ok = (L > 0.0f && std::isfinite(L));
        out[static_cast<std::size_t>(d)] = ok ? (acc_per_d[static_cast<std::size_t>(d)] / L) : 0.0f;
    }
    return out;
}

// High-precision FP64 reference full-sequence attention.
std::vector<float> run_fp64_reference(const std::vector<float>& q,
                                      const std::vector<float>& k_mat,
                                      const std::vector<float>& v_mat,
                                      const std::vector<uint8_t>& valid_mask,
                                      const std::vector<float>& score_override,
                                      int seq_len,
                                      int hd,
                                      float scale) {
    std::vector<double> scores(static_cast<std::size_t>(seq_len), -std::numeric_limits<double>::infinity());
    double max_s = -std::numeric_limits<double>::infinity();
    for (int tok = 0; tok < seq_len; ++tok) {
        if (!valid_mask[static_cast<std::size_t>(tok)]) continue;
        double s = 0.0;
        if (!score_override.empty()) {
            s = static_cast<double>(score_override[static_cast<std::size_t>(tok)]);
        } else {
            for (int d = 0; d < hd; ++d) {
                s += static_cast<double>(q[static_cast<std::size_t>(d)]) *
                     static_cast<double>(k_mat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(hd) +
                                               static_cast<std::size_t>(d)]);
            }
            s *= static_cast<double>(scale);
        }
        if (std::isfinite(s)) {
            scores[static_cast<std::size_t>(tok)] = s;
            if (s > max_s) max_s = s;
        }
    }
    std::vector<float> out(static_cast<std::size_t>(hd), 0.0f);
    if (!std::isfinite(max_s)) return out;

    double denom = 0.0;
    std::vector<double> acc(static_cast<std::size_t>(hd), 0.0);
    for (int tok = 0; tok < seq_len; ++tok) {
        if (!std::isfinite(scores[static_cast<std::size_t>(tok)])) continue;
        const double w = std::exp(scores[static_cast<std::size_t>(tok)] - max_s);
        denom += w;
        for (int d = 0; d < hd; ++d) {
            acc[static_cast<std::size_t>(d)] +=
                w * static_cast<double>(v_mat[static_cast<std::size_t>(tok) * static_cast<std::size_t>(hd) +
                                              static_cast<std::size_t>(d)]);
        }
    }
    if (denom > 0.0 && std::isfinite(denom)) {
        for (int d = 0; d < hd; ++d) {
            out[static_cast<std::size_t>(d)] = static_cast<float>(acc[static_cast<std::size_t>(d)] / denom);
        }
    }
    return out;
}

bool test_wave32_reduction_bit_exact_parity() {
    std::mt19937 rng(0x78005EEDu);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (int trial = 0; trial < 200; ++trial) {
        std::array<float, kWave32> vals{};
        for (int l = 0; l < kWave32; ++l) vals[static_cast<std::size_t>(l)] = dist(rng);

        const auto xor_sum = sim_wave32_reduce_sum_xor(vals);
        const float down_sum = sim_wave32_reduce_sum_down_lane0(vals);
        const float stack_sum = sim_lane_cell_butterfly_stack(vals);

        if (!expect(bits_equal(xor_sum[0], down_sum),
                    "Wave32 5-step XOR sum[0] must be 0-ULP bit-exact with 5-step shfl_down sum[0]")) {
            return false;
        }
        if (!expect(bits_equal(xor_sum[0], stack_sum),
                    "Wave32 5-step XOR sum[0] must be 0-ULP bit-exact with LANE_CELL 5-bit-reversed stack")) {
            return false;
        }

        // Verify Wave32 max reduction matches serial fmax across all 32 lanes.
        float serial_max = -FLT_MAX;
        for (int l = 0; l < kWave32; ++l) serial_max = std::fmax(serial_max, vals[static_cast<std::size_t>(l)]);
        const auto xor_max = sim_wave32_reduce_max_xor(vals);
        for (int l = 0; l < kWave32; ++l) {
            if (!expect(bits_equal(xor_max[static_cast<std::size_t>(l)], serial_max),
                        "Wave32 5-step XOR max must broadcast exact max to all 32 lanes")) {
                return false;
            }
        }
    }
    return true;
}

bool test_reduce12_bit_exact_parity() {
    std::mt19937 rng(0x12121212u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    for (int g : {4, 8, 12, 16}) {
        for (int trial = 0; trial < 32; ++trial) {
            std::array<std::array<float, 16>, kWave32> part{};
            for (int l = 0; l < kWave32; ++l) {
                for (int h = 0; h < 16; ++h) {
                    part[static_cast<std::size_t>(l)][static_cast<std::size_t>(h)] = (h < g) ? dist(rng) : 0.0f;
                }
            }
            const auto r12 = sim_reduce12(part);
            for (int h = 0; h < g; ++h) {
                std::array<float, kWave32> head_lanes{};
                for (int l = 0; l < kWave32; ++l) {
                    head_lanes[static_cast<std::size_t>(l)] =
                        part[static_cast<std::size_t>(l)][static_cast<std::size_t>(h)];
                }
                const float ref = sim_wave32_reduce_sum_xor(head_lanes)[0];
                if (!expect(bits_equal(r12[static_cast<std::size_t>(h)], ref),
                            "reduce12 head score must be 0-ULP bit-exact with Wave32 warp_sum")) {
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_online_softmax_randomized_shapes() {
    std::mt19937 rng(0x49530601u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const std::vector<int> head_dims = {33, 64, 96, 128, 192, 256, 300};
    const std::vector<int> seq_lens = {1, 7, 15, 31, 32, 33, 63, 64, 65, 97, 128, 129, 255, 256, 300, 513};

    for (int hd : head_dims) {
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int seq_len : seq_lens) {
            std::vector<float> q(static_cast<std::size_t>(hd));
            std::vector<float> k_mat(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hd));
            std::vector<float> v_mat(static_cast<std::size_t>(seq_len) * static_cast<std::size_t>(hd));
            std::vector<uint8_t> mask(static_cast<std::size_t>(seq_len), 1u);

            for (float& x : q) x = dist(rng);
            for (float& x : k_mat) x = dist(rng);
            for (float& x : v_mat) x = dist(rng);
            // Randomly mask ~15% of tokens (leaving at least token 0 unmasked).
            for (int t = 1; t < seq_len; ++t) {
                if ((rng() % 7u) == 0u) mask[static_cast<std::size_t>(t)] = 0u;
            }

            const int n_chunks = std::max(1, (seq_len + kChunk - 1) / kChunk);
            const auto cp = run_chunk_pass(q, k_mat, v_mat, mask, {}, seq_len, hd, scale);
            const auto out_v1 = run_merge_v1_wave32(cp, n_chunks, hd);
            const auto out_v2 = run_merge_v2(cp, n_chunks, seq_len, hd, /*owner=*/false);
            const auto out_v2_owner = run_merge_v2(cp, n_chunks, seq_len, hd, /*owner=*/true);
            const auto out_ref = run_fp64_reference(q, k_mat, v_mat, mask, {}, seq_len, hd, scale);

            for (int d = 0; d < hd; ++d) {
                const std::size_t idx = static_cast<std::size_t>(d);
                if (!expect(bits_equal(out_v1[idx], out_v2[idx]),
                            "merge_v1 (Wave32 max) and merge_v2 must be 0-ULP bit-exact")) {
                    return false;
                }
                if (!expect(bits_equal(out_v1[idx], out_v2_owner[idx]),
                            "merge_v1 and merge_v2 (owner fold) must be 0-ULP bit-exact")) {
                    return false;
                }
                if (!expect(std::isfinite(out_v1[idx]), "attention output must be finite")) {
                    return false;
                }
                const float err = std::fabs(out_v1[idx] - out_ref[idx]);
                if (!expect(err <= 2e-5f, "chunked online-softmax must match FP64 reference within 2e-5")) {
                    std::fprintf(stderr, "  hd=%d seq_len=%d d=%d v1=%.7f ref=%.7f err=%.7f\n",
                                 hd, seq_len, d, out_v1[idx], out_ref[idx], err);
                    return false;
                }
            }
        }
    }
    return true;
}

bool test_edge_cases_neg_inf_and_masks() {
    constexpr int hd = 256;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    std::mt19937 rng(0xE06EC45Eu);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);

    // Case 1: All tokens masked out -> exact 0.0f output, zero NaN.
    for (int seq_len : {1, 31, 64, 97}) {
        std::vector<float> q(hd, 0.5f);
        std::vector<float> k_mat(static_cast<std::size_t>(seq_len) * hd, 0.25f);
        std::vector<float> v_mat(static_cast<std::size_t>(seq_len) * hd, 1.5f);
        std::vector<uint8_t> mask(static_cast<std::size_t>(seq_len), 0u);
        const int n_chunks = std::max(1, (seq_len + kChunk - 1) / kChunk);
        const auto cp = run_chunk_pass(q, k_mat, v_mat, mask, {}, seq_len, hd, scale);
        const auto out_v1 = run_merge_v1_wave32(cp, n_chunks, hd);
        const auto out_v2 = run_merge_v2(cp, n_chunks, seq_len, hd, false);
        for (int d = 0; d < hd; ++d) {
            if (!expect(bits_equal(out_v1[static_cast<std::size_t>(d)], 0.0f) &&
                        bits_equal(out_v2[static_cast<std::size_t>(d)], 0.0f),
                        "all-masked sequence must output exact 0.0f without NaN")) {
                return false;
            }
        }
    }

    // Case 2: All scores are -inf -> exact 0.0f output, zero NaN.
    {
        constexpr int seq_len = 75;
        std::vector<float> q(hd, 1.0f);
        std::vector<float> k_mat(seq_len * hd, 1.0f);
        std::vector<float> v_mat(seq_len * hd, 3.0f);
        std::vector<uint8_t> mask(seq_len, 1u);
        std::vector<float> scores(seq_len, -std::numeric_limits<float>::infinity());
        const int n_chunks = (seq_len + kChunk - 1) / kChunk;
        const auto cp = run_chunk_pass(q, k_mat, v_mat, mask, scores, seq_len, hd, scale);
        const auto out_v1 = run_merge_v1_wave32(cp, n_chunks, hd);
        const auto out_v2 = run_merge_v2(cp, n_chunks, seq_len, hd, true);
        for (int d = 0; d < hd; ++d) {
            if (!expect(bits_equal(out_v1[static_cast<std::size_t>(d)], 0.0f) &&
                        bits_equal(out_v2[static_cast<std::size_t>(d)], 0.0f),
                        "all -inf scores must output exact 0.0f without NaN")) {
                return false;
            }
        }
    }

    // Case 3: Mixed -inf, -FLT_MAX, extreme high/low logits (+80 / -80), and trailing partial chunk.
    {
        constexpr int seq_len = 195;  // 3 full chunks + 3 tail tokens
        std::vector<float> q(hd, 0.0f);
        std::vector<float> k_mat(seq_len * hd, 0.0f);
        std::vector<float> v_mat(seq_len * hd);
        for (float& x : v_mat) x = dist(rng);
        std::vector<uint8_t> mask(seq_len, 1u);
        std::vector<float> scores(seq_len, -std::numeric_limits<float>::infinity());
        // Chunk 0: all -inf
        // Chunk 1: sparse finite + masked holes
        scores[64] = -80.0f;
        scores[70] = 79.5f;
        scores[71] = 80.0f;
        mask[72] = 0u;
        scores[73] = -FLT_MAX;
        // Chunk 2: all masked
        for (int t = 128; t < 192; ++t) mask[static_cast<std::size_t>(t)] = 0u;
        // Chunk 3 (partial, 3 tokens): one finite, one -inf, one masked
        scores[192] = 78.0f;
        scores[193] = -std::numeric_limits<float>::infinity();
        mask[194] = 0u;

        const int n_chunks = (seq_len + kChunk - 1) / kChunk;
        const auto cp = run_chunk_pass(q, k_mat, v_mat, mask, scores, seq_len, hd, scale);
        const auto out_v1 = run_merge_v1_wave32(cp, n_chunks, hd);
        const auto out_v2 = run_merge_v2(cp, n_chunks, seq_len, hd, false);
        const auto out_v2_owner = run_merge_v2(cp, n_chunks, seq_len, hd, true);
        const auto out_ref = run_fp64_reference(q, k_mat, v_mat, mask, scores, seq_len, hd, scale);

        for (int d = 0; d < hd; ++d) {
            const std::size_t idx = static_cast<std::size_t>(d);
            if (!expect(bits_equal(out_v1[idx], out_v2[idx]) && bits_equal(out_v1[idx], out_v2_owner[idx]),
                        "mixed -inf / extreme logits merge_v1 vs merge_v2 must be 0-ULP bit-exact")) {
                return false;
            }
            if (!expect(std::isfinite(out_v1[idx]) && std::fabs(out_v1[idx] - out_ref[idx]) <= 1e-5f,
                        "mixed -inf / extreme logits must match FP64 reference without overflow/NaN")) {
                return false;
            }
        }
    }
    return true;
}

bool test_lds_alignment_and_budget() {
    constexpr int kG = 12;
    constexpr int kHd = 256;
    alignas(16) float sq[kG][kHd]{};
    alignas(16) float sp[kG][kChunk + 1]{};
    alignas(16) long long srow[kChunk]{};
    alignas(16) float sm_w[64]{};
    alignas(16) float sm_l[64]{};

    if (!expect((reinterpret_cast<std::uintptr_t>(&sq[0][0]) & 15u) == 0u, "sq must be 16B aligned")) return false;
    if (!expect((reinterpret_cast<std::uintptr_t>(&sp[0][0]) & 15u) == 0u, "sp must be 16B aligned")) return false;
    if (!expect((reinterpret_cast<std::uintptr_t>(&srow[0]) & 15u) == 0u, "srow must be 16B aligned")) return false;
    if (!expect((reinterpret_cast<std::uintptr_t>(&sm_w[0]) & 15u) == 0u, "sm_w must be 16B aligned")) return false;
    if (!expect((reinterpret_cast<std::uintptr_t>(&sm_l[0]) & 15u) == 0u, "sm_l must be 16B aligned")) return false;

    // Verify aliased spt[CHUNK][G] and sv_scale[8][CHUNK] inside sq are 16B aligned and fit within sq.
    float* spt_base = &sq[0][0];
    float* sv_scale_base = &sq[0][0] + kChunk * kG;
    if (!expect((reinterpret_cast<std::uintptr_t>(spt_base) & 15u) == 0u, "spt alias must be 16B aligned")) {
        return false;
    }
    if (!expect((reinterpret_cast<std::uintptr_t>(sv_scale_base) & 15u) == 0u, "sv_scale alias must be 16B aligned")) {
        return false;
    }
    if (!expect(static_cast<std::size_t>(kChunk * kG + 8 * kChunk) <= static_cast<std::size_t>(kG * kHd),
                "spt + sv_scale must fit inside dead sq LDS")) {
        return false;
    }
    const std::size_t chunk_lds = sizeof(sq) + sizeof(sp) + sizeof(srow);
    if (!expect(chunk_lds <= kGfx1101MaxLdsBytes, "chunk kernel LDS must fit gfx1101 64 KB/CU")) return false;
    if (!expect(chunk_lds <= 16384u, "chunk kernel LDS should stay <= 16 KB for >= 2-4 blocks/CU occupancy")) {
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (!test_wave32_reduction_bit_exact_parity()) return 1;
    if (!test_reduce12_bit_exact_parity()) return 1;
    if (!test_online_softmax_randomized_shapes()) return 1;
    if (!test_edge_cases_neg_inf_and_masks()) return 1;
    if (!test_lds_alignment_and_budget()) return 1;
    std::printf("rx7800xt_qsa_decode_attn_test: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
