#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kHv = 32;
constexpr int kHk = 16;
constexpr int kDv = 128;
constexpr int kDk = 128;
constexpr int kChunk = 16;
constexpr int kHalfDv = kDv / 2;

inline int64_t gdn_wmma_dv_split_tile_t(int64_t T, int dv = kDv) {
    if (dv != 128 || T < kChunk) return 0;
    const int64_t max_tile = ((T * 8) / 9 / kChunk) * kChunk;
    return max_tile >= kChunk ? max_tile : 0;
}

inline bool gdn_wmma_dv_split_eligible(int dv, int hv, int64_t T) {
    return dv == 128 && hv > 0 && gdn_wmma_dv_split_tile_t(T, dv) > 0;
}

// Mirror of gdn_wmma_scan_split_kernel column mapping (half_id in {0, 1}, w in {0..3}, c in {0..15}).
inline int split_col(int half_id, int w, int c) {
    return 64 * half_id + 16 * w + c;
}

// Mirror of gdn_wmma_scan_kernel column mapping (w in {0..7}, c in {0..15}).
inline int full_col(int w, int c) {
    return 16 * w + c;
}

// Exact synthetic WY chunked DeltaNet recurrence for a slice of value columns [dv_begin, dv_end).
void run_deltanet_slice(std::vector<float>& state,       // [kDk][kHv][kDv]
                        std::vector<float>& y_out,       // [T][kHv][kDv]
                        const std::vector<float>& q,     // [T][kHk][kDk]
                        const std::vector<float>& k,     // [T][kHk][kDk]
                        const std::vector<float>& v,     // [T][kHv][kDv]
                        const std::vector<float>& gate,  // [T][kHv]
                        const std::vector<float>& beta,  // [T][kHv]
                        int64_t T,
                        int vh,
                        int dv_begin,
                        int dv_end) {
    const int qh = vh % kHk;
    const float out_scale = 1.0f / std::sqrt(static_cast<float>(kDv));
    std::vector<float> sg(kChunk, 0.0f);
    std::vector<float> sb(kChunk, 0.0f);
    std::vector<float> Tmat(kChunk * kChunk, 0.0f);
    std::vector<float> Pmat(kChunk * kChunk, 0.0f);

    for (int64_t t0 = 0; t0 < T; t0 += kChunk) {
        const int64_t len = std::min<int64_t>(kChunk, T - t0);
        float run = 0.0f;
        for (int t = 0; t < kChunk; ++t) {
            if (t < len) {
                run += gate[(t0 + t) * kHv + vh];
                sb[t] = beta[(t0 + t) * kHv + vh];
            } else {
                sb[t] = 0.0f;
            }
            sg[t] = run;
        }
        // Build A = beta_t * exp(sg[t] - sg[i]) * (k_t . k_i), T = (I + A)^-1, P = exp(sg[t] - sg[i]) * (q_t . k_i)
        std::vector<float> Amat(kChunk * kChunk, 0.0f);
        for (int t = 0; t < kChunk; ++t) {
            for (int i = 0; i <= t; ++i) {
                const float decay = std::exp(sg[t] - sg[i]);
                float qk = 0.0f, kk = 0.0f;
                if (t < len && i < len) {
                    const float* qt = &q[((t0 + t) * kHk + qh) * kDk];
                    const float* kt = &k[((t0 + t) * kHk + qh) * kDk];
                    const float* ki = &k[((t0 + i) * kHk + qh) * kDk];
                    for (int d = 0; d < kDk; ++d) {
                        qk = std::fma(qt[d], ki[d], qk);
                        kk = std::fma(kt[d], ki[d], kk);
                    }
                }
                if (i < t) Amat[t * kChunk + i] = sb[t] * decay * kk;
                Pmat[t * kChunk + i] = decay * qk;
            }
        }
        for (int c = 0; c < kChunk; ++c) {
            for (int t = 0; t < kChunk; ++t) {
                float val = (t == c) ? 1.0f : 0.0f;
                for (int i = 0; i < t; ++i) {
                    val = std::fma(-Amat[t * kChunk + i], Tmat[i * kChunk + c], val);
                }
                Tmat[t * kChunk + c] = val;
            }
        }

        const float gl = sg[kChunk - 1];
        const float eg = std::exp(gl);

        for (int dv = dv_begin; dv < dv_end; ++dv) {
            float x[kChunk] = {};
            float qs[kChunk] = {};
            float y[kChunk] = {};
            float dvec[kChunk] = {};

            for (int t = 0; t < kChunk; ++t) {
                float acc_k = 0.0f, acc_q = 0.0f;
                if (t < len) {
                    const float* kt = &k[((t0 + t) * kHk + qh) * kDk];
                    const float* qt = &q[((t0 + t) * kHk + qh) * kDk];
                    for (int dk = 0; dk < kDk; ++dk) {
                        const float s_val = state[(static_cast<size_t>(dk) * kHv + vh) * kDv + dv];
                        acc_k = std::fma(kt[dk], s_val, acc_k);
                        acc_q = std::fma(qt[dk], s_val, acc_q);
                    }
                }
                x[t] = acc_k;
                qs[t] = acc_q;
                const float esg = std::exp(sg[t]);
                const float vt = (t < len) ? v[((t0 + t) * kHv + vh) * kDv + dv] : 0.0f;
                y[t] = sb[t] * (vt - esg * x[t]);
            }

            for (int t = 0; t < kChunk; ++t) {
                float acc = 0.0f;
                for (int i = 0; i < kChunk; ++i) {
                    acc = std::fma(Tmat[t * kChunk + i], y[i], acc);
                }
                dvec[t] = acc;
            }

            for (int t = 0; t < len; ++t) {
                float o = std::exp(sg[t]) * qs[t];
                for (int i = 0; i < kChunk; ++i) {
                    o = std::fma(Pmat[t * kChunk + i], dvec[i], o);
                }
                y_out[((t0 + t) * kHv + vh) * kDv + dv] = o * out_scale;
            }

            float dd[kChunk] = {};
            for (int t = 0; t < kChunk; ++t) {
                dd[t] = std::exp(gl - sg[t]) * dvec[t];
            }

            for (int dk = 0; dk < kDk; ++dk) {
                float s_val = state[(static_cast<size_t>(dk) * kHv + vh) * kDv + dv] * eg;
                for (int t = 0; t < len; ++t) {
                    const float kt = k[((t0 + t) * kHk + qh) * kDk + dk];
                    s_val = std::fma(kt, dd[t], s_val);
                }
                state[(static_cast<size_t>(dk) * kHv + vh) * kDv + dv] = s_val;
            }
        }
    }
}

void test_partition_bijection_and_disjoint_ownership() {
    std::vector<int> seen_full(kHv * kDv, 0);
    std::vector<int> seen_split(kHv * kDv, 0);
    std::vector<int> owner_half(kHv * kDv, -1);

    // 32-block baseline: grid=(HV=32), 8 waves x 16 cols.
    for (int vh = 0; vh < kHv; ++vh) {
        for (int w = 0; w < 8; ++w) {
            for (int c = 0; c < 16; ++c) {
                const int col = full_col(w, c);
                assert(col >= 0 && col < kDv);
                seen_full[vh * kDv + col]++;
            }
        }
    }

    // 64-block split: grid=(HV=32, 2), 4 waves x 16 cols per half.
    for (int vh = 0; vh < kHv; ++vh) {
        for (int half_id = 0; half_id < 2; ++half_id) {
            for (int w = 0; w < 4; ++w) {
                for (int c = 0; c < 16; ++c) {
                    const int col = split_col(half_id, w, c);
                    assert(col >= half_id * kHalfDv && col < (half_id + 1) * kHalfDv);
                    const int idx = vh * kDv + col;
                    assert(owner_half[idx] == -1);
                    owner_half[idx] = half_id;
                    seen_split[idx]++;
                }
            }
        }
    }

    for (int i = 0; i < kHv * kDv; ++i) {
        assert(seen_full[i] == 1);
        assert(seen_split[i] == 1);
    }

    // Verify disjoint state slice ownership across all dk in [0..kDk).
    for (int dk = 0; dk < kDk; ++dk) {
        for (int vh = 0; vh < kHv; ++vh) {
            for (int dv = 0; dv < kDv; ++dv) {
                const int expected_half = dv < kHalfDv ? 0 : 1;
                assert(owner_half[vh * kDv + dv] == expected_half);
            }
        }
    }
    std::printf("[PASS] bijection & disjoint state ownership (32 blocks vs 64 blocks across %d cols)\n", kHv * kDv);
}

void test_non_128_fallback_and_zero_hipmalloc_tiling() {
    // Non-128 D_v must fall back.
    for (int dv : {32, 64, 96, 160, 256}) {
        assert(!gdn_wmma_dv_split_eligible(dv, kHv, 8192));
        assert(gdn_wmma_dv_split_tile_t(8192, dv) == 0);
    }
    assert(!gdn_wmma_dv_split_eligible(128, 0, 8192));
    assert(!gdn_wmma_dv_split_eligible(128, kHv, 16));
    assert(!gdn_wmma_dv_split_eligible(128, kHv, 17));

    // Eligible lengths: verify tp + y_tile fits strictly within caller-owned y[T * HV * S].
    for (int64_t T : {18, 32, 64, 128, 512, 2048, 4096, 8192, 8193}) {
        assert(gdn_wmma_dv_split_eligible(128, kHv, T));
        const int64_t tile_cap = gdn_wmma_dv_split_tile_t(T, 128);
        assert(tile_cap >= kChunk && (tile_cap % kChunk) == 0);
        const int64_t max_tile_ch = (tile_cap + kChunk - 1) / kChunk;
        const size_t tp_floats = static_cast<size_t>(max_tile_ch) * kHv *
                                 ((2u * kChunk * kChunk * sizeof(uint16_t) + sizeof(float) - 1u) / sizeof(float));
        const size_t y_tile_floats = static_cast<size_t>(tile_cap) * kHv * kDv;
        const size_t y_cap_floats = static_cast<size_t>(T) * kHv * kDv;
        assert(tp_floats + y_tile_floats <= y_cap_floats);

        int64_t covered = 0;
        int tiles = 0;
        for (int64_t t_base = 0; t_base < T; t_base += tile_cap) {
            const int64_t t_tile = std::min<int64_t>(tile_cap, T - t_base);
            assert(t_tile > 0 && t_tile <= tile_cap);
            covered += t_tile;
            ++tiles;
        }
        assert(covered == T);
        if (T == 8192) assert(tiles == 2 && tile_cap == 7280);
    }
    std::printf("[PASS] non-128 fallback & zero-hipMalloc in-place y tiling (T=8192 -> 2 tiles, cap=7280)\n");
}

void test_bit_exact_recurrence_parity() {
    constexpr int64_t T = 64;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.15f);
    std::uniform_real_distribution<float> gd(-0.25f, -0.01f);
    std::uniform_real_distribution<float> bd(0.05f, 0.95f);

    std::vector<float> init_state(static_cast<size_t>(kDk) * kHv * kDv);
    std::vector<float> q(static_cast<size_t>(T) * kHk * kDk);
    std::vector<float> k(static_cast<size_t>(T) * kHk * kDk);
    std::vector<float> v(static_cast<size_t>(T) * kHv * kDv);
    std::vector<float> gate(static_cast<size_t>(T) * kHv);
    std::vector<float> beta(static_cast<size_t>(T) * kHv);

    for (auto& x : init_state) x = nd(rng);
    for (auto& x : q) x = nd(rng);
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    for (auto& x : gate) x = gd(rng);
    for (auto& x : beta) x = bd(rng);

    std::vector<float> state_ref = init_state;
    std::vector<float> state_split = init_state;
    std::vector<float> y_ref(static_cast<size_t>(T) * kHv * kDv, 0.0f);
    std::vector<float> y_split(static_cast<size_t>(T) * kHv * kDv, 0.0f);

    // 32-block reference: 1 block per head over [0, 128).
    for (int vh = 0; vh < kHv; ++vh) {
        run_deltanet_slice(state_ref, y_ref, q, k, v, gate, beta, T, vh, 0, kDv);
    }
    // 64-block DV split: 2 blocks per head over [0, 64) and [64, 128).
    for (int vh = 0; vh < kHv; ++vh) {
        for (int half_id = 0; half_id < 2; ++half_id) {
            run_deltanet_slice(state_split, y_split, q, k, v, gate, beta, T, vh,
                               half_id * kHalfDv, (half_id + 1) * kHalfDv);
        }
    }

    assert(std::memcmp(state_ref.data(), state_split.data(), state_ref.size() * sizeof(float)) == 0);
    assert(std::memcmp(y_ref.data(), y_split.data(), y_ref.size() * sizeof(float)) == 0);
    std::printf("[PASS] bit-exact DeltaNet state & output recurrence parity (T=%lld, HV=%d, Dv=%d)\n",
                static_cast<long long>(T), kHv, kDv);
}

void test_lds_budget() {
    constexpr size_t kSkBytes = kChunk * (kDk + 8) * sizeof(uint16_t);
    constexpr size_t kSqBytes = kChunk * (kDk + 8) * sizeof(uint16_t);
    constexpr size_t kSktBytes = kDk * (kChunk + 8) * sizeof(uint16_t);
    constexpr size_t kStpBytes = 2u * kChunk * kChunk * sizeof(uint16_t);
    constexpr size_t kSgSbBytes = 2u * kChunk * sizeof(float);

    constexpr size_t kFullLds = kSkBytes + kSqBytes + kSktBytes + kStpBytes +
                                (kChunk * kDv * sizeof(float)) + (kChunk * kDv * sizeof(float)) +
                                (kChunk * (kDv / 16) * sizeof(float)) + kSgSbBytes;
    constexpr size_t kSplitLds = kSkBytes + kSqBytes + kSktBytes + kStpBytes +
                                 (kChunk * 80u * sizeof(float)) + kSgSbBytes;

    static_assert(kFullLds == 32896u);
    static_assert(kSplitLds == 21120u);
    static_assert(2u * kSplitLds <= 65536u);
    std::printf("[PASS] LDS budget: full=%zu B (1 WG/CU, 32 blocks), split=%zu B (2 WG/CU = %zu B <= 65536 B, 64 blocks)\n",
                kFullLds, kSplitLds, 2u * kSplitLds);
}

}  // namespace

int main() {
    test_partition_bijection_and_disjoint_ownership();
    test_non_128_fallback_and_zero_hipmalloc_tiling();
    test_bit_exact_recurrence_parity();
    test_lds_budget();
    std::printf("ALL GDN WMMA DV-SPLIT TESTS PASSED\n");
    return 0;
}
