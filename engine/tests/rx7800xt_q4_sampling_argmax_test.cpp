#include "q4_sampling.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using strata::q4lite::SpecSampling;
using strata::q4lite::apply_pen_window;

// Original std::sort reference implementation of apply_pen_window for 0-ULP parity checks.
void apply_pen_window_sort_ref(
    float* lg,
    int V,
    const SpecSampling& q,
    const int* seq_data,
    int seq_n,
    const int* extra_data,
    int extra_n,
    std::vector<int>& scratch) {
    if (!lg || V <= 0 || q.pen_last_n == 0 || !q.has_penalty()) return;
    const int total_n = seq_n + extra_n;
    int lo = q.pen_last_n < 0 ? 0 : std::max(0, total_n - q.pen_last_n);
    if (q.pen_from >= 0) lo = std::max(lo, std::min(q.pen_from, total_n));
    scratch.clear();
    for (int i = lo; i < seq_n; ++i) {
        const int tok = seq_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    const int extra_lo = std::max(lo, seq_n) - seq_n;
    for (int i = extra_lo; i < extra_n; ++i) {
        const int tok = extra_data[i];
        if (tok >= 0 && tok < V) scratch.push_back(tok);
    }
    std::sort(scratch.begin(), scratch.end());
    for (size_t a = 0; a < scratch.size();) {
        size_t b = a;
        while (b < scratch.size() && scratch[b] == scratch[a]) ++b;
        float& x = lg[scratch[a]];
        if (q.pen_repeat != 1.0f) x = x > 0 ? x / q.pen_repeat : x * q.pen_repeat;
        x -= q.pen_freq * static_cast<float>(b - a) + q.pen_present;
        a = b;
    }
}

bool floats_bit_exact(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) {
            return false;
        }
    }
    return true;
}

void test_apply_pen_window_parity() {
    std::mt19937 rng(0x57A7A49u);

    const std::array<int, 7> pen_last_n_cases = {0, -1, 1, 64, 256, 257, 512};
    const std::array<int, 7> vocab_cases = {1, 7, 32, 128, 512, 2048, 8192};

    std::vector<int> scratch_opt;
    std::vector<int> scratch_ref;
    int total_cases = 0;

    // 1. Exhaustive edge-case matrix
    for (int V : vocab_cases) {
        std::uniform_real_distribution<float> logit_dist(-12.0f, 12.0f);
        std::vector<float> base_logits(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) {
            if (i % 19 == 0) base_logits[static_cast<size_t>(i)] = 0.0f;
            else if (i % 23 == 0) base_logits[static_cast<size_t>(i)] = -0.0f;
            else base_logits[static_cast<size_t>(i)] = logit_dist(rng);
        }

        for (int pen_last_n : pen_last_n_cases) {
            const std::array<int, 4> seq_lens = {0, 1, 128, 320};
            const std::array<int, 3> extra_lens = {0, 1, 48};
            for (int seq_n : seq_lens) {
                for (int extra_n : extra_lens) {
                    const int total_n = seq_n + extra_n;
                    std::vector<int> seq(static_cast<size_t>(seq_n));
                    std::vector<int> extra(static_cast<size_t>(extra_n));
                    std::uniform_int_distribution<int> tok_dist(-3, V + 3);
                    for (int& t : seq) t = tok_dist(rng);
                    for (int& t : extra) t = tok_dist(rng);

                    const std::array<int, 5> pen_from_cases = {
                        -1, 0, total_n / 2, seq_n, total_n + 5};
                    for (int pen_from : pen_from_cases) {
                        SpecSampling q{};
                        q.pen_repeat = (total_cases % 3 == 0) ? 1.0f : 1.15f;
                        q.pen_freq = (total_cases % 4 == 0) ? 0.0f : 0.25f;
                        q.pen_present = (total_cases % 5 == 0) ? 0.0f : 0.1f;
                        q.pen_last_n = pen_last_n;
                        q.pen_from = pen_from;

                        std::vector<float> lg_opt = base_logits;
                        std::vector<float> lg_ref = base_logits;

                        const int* seq_ptr = seq_n > 0 ? seq.data() : nullptr;
                        const int* extra_ptr = extra_n > 0 ? extra.data() : nullptr;

                        apply_pen_window(lg_opt.data(), V, q, seq_ptr, seq_n, extra_ptr, extra_n, scratch_opt);
                        apply_pen_window_sort_ref(lg_ref.data(), V, q, seq_ptr, seq_n, extra_ptr, extra_n, scratch_ref);

                        if (!floats_bit_exact(lg_opt, lg_ref)) {
                            std::fprintf(stderr,
                                "FAIL: apply_pen_window parity mismatch (V=%d pen_last_n=%d seq_n=%d extra_n=%d pen_from=%d)\n",
                                V, pen_last_n, seq_n, extra_n, pen_from);
                            std::exit(1);
                        }
                        ++total_cases;
                    }
                }
            }
        }
    }

    // 2. Stress test: 256 all-distinct tokens (max load factor 0.5) & 256 all-identical tokens & hash-colliding keys
    {
        constexpr int V = 152064;
        std::vector<float> base_logits(V);
        std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
        for (float& x : base_logits) x = dist(rng);

        SpecSampling q{};
        q.pen_repeat = 1.12f;
        q.pen_freq = 0.08f;
        q.pen_present = 0.15f;
        q.pen_last_n = 256;

        // All 256 distinct
        std::vector<int> seq_distinct(256);
        for (int i = 0; i < 256; ++i) seq_distinct[static_cast<size_t>(i)] = (i * 593) % V;
        // All 256 identical
        std::vector<int> seq_same(256, 42424);
        // Deliberate hash-bucket collisions: keys sharing top 9 bits after multiplying by 2654435761u
        std::vector<int> seq_collide;
        seq_collide.reserve(256);
        for (int tok = 0; tok < V && static_cast<int>(seq_collide.size()) < 256; ++tok) {
            if (((static_cast<uint32_t>(tok) * 2654435761u) >> 23) == 7u) {
                seq_collide.push_back(tok);
            }
        }

        for (const auto& seq : {seq_distinct, seq_same, seq_collide}) {
            std::vector<float> lg_opt = base_logits;
            std::vector<float> lg_ref = base_logits;
            apply_pen_window(lg_opt.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_opt);
            apply_pen_window_sort_ref(lg_ref.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_ref);
            if (!floats_bit_exact(lg_opt, lg_ref)) {
                std::fprintf(stderr, "FAIL: apply_pen_window stress test parity mismatch\n");
                std::exit(1);
            }
            ++total_cases;
        }
    }

    std::printf("[PASS] apply_pen_window bit-exact (0-ULP) parity: %d cases verified\n", total_cases);
}

void benchmark_apply_pen_window() {
    constexpr int V = 152064;
    std::mt19937 rng(0xB34C4u);
    std::uniform_real_distribution<float> logit_dist(-10.0f, 10.0f);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);

    std::vector<float> logits_base(V);
    for (float& x : logits_base) x = logit_dist(rng);
    std::vector<float> logits_opt = logits_base;
    std::vector<float> logits_ref = logits_base;

    std::vector<int> seq(1024);
    for (int& t : seq) t = tok_dist(rng);

    std::vector<int> scratch_opt;
    std::vector<int> scratch_ref;
    scratch_opt.reserve(512);
    scratch_ref.reserve(512);

    for (int W : {64, 128, 256}) {
        SpecSampling q{};
        q.pen_repeat = 1.1f;
        q.pen_freq = 0.05f;
        q.pen_present = 0.1f;
        q.pen_last_n = W;

        constexpr int kIters = 20000;
        // Warmup
        for (int i = 0; i < 500; ++i) {
            apply_pen_window(logits_opt.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_opt);
            apply_pen_window_sort_ref(logits_ref.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_ref);
        }

        // Reset logits
        logits_opt = logits_base;
        logits_ref = logits_base;

        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            apply_pen_window(logits_opt.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_opt);
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) {
            apply_pen_window_sort_ref(logits_ref.data(), V, q, seq.data(), static_cast<int>(seq.size()), nullptr, 0, scratch_ref);
        }
        const auto t2 = std::chrono::steady_clock::now();

        if (!floats_bit_exact(logits_opt, logits_ref)) {
            std::fprintf(stderr, "FAIL: benchmark logits diverged at W=%d\n", W);
            std::exit(1);
        }

        const double ns_opt = std::chrono::duration<double, std::nano>(t1 - t0).count() / kIters;
        const double ns_ref = std::chrono::duration<double, std::nano>(t2 - t1).count() / kIters;
        std::printf("[BENCH] apply_pen_window W=%3d: sort_ref=%.1f ns/call, stack_hash=%.1f ns/call, speedup=%.2fx\n",
            W, ns_ref, ns_opt, ns_ref / ns_opt);
    }
}

// ---- Exact host reference simulation of k_argmax_par_w32 + argmax_par_epilogue<true> ----
constexpr int kArgNb = 64;
constexpr int kArgThr = 256;
constexpr float kInitNeg = -3.402823466e38f;

inline void arg_better(float& bv, int& bi, float ov, int oi) noexcept {
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

// Simulates the 5-step Wave32 butterfly XOR shuffle reduction (masks 16, 8, 4, 2, 1)
void sim_w32_reduce_argmax(std::array<float, 32>& mv, std::array<int, 32>& mi) {
    for (int mask : {16, 8, 4, 2, 1}) {
        std::array<float, 32> next_v = mv;
        std::array<int, 32> next_i = mi;
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ mask;
            arg_better(next_v[static_cast<size_t>(lane)], next_i[static_cast<size_t>(lane)],
                       mv[static_cast<size_t>(partner)], mi[static_cast<size_t>(partner)]);
        }
        mv = next_v;
        mi = next_i;
    }
}

// Simulates w32_reduce_argmax8 (masks 4, 2, 1)
void sim_w32_reduce_argmax8(std::array<float, 32>& mv, std::array<int, 32>& mi) {
    for (int mask : {4, 2, 1}) {
        std::array<float, 32> next_v = mv;
        std::array<int, 32> next_i = mi;
        for (int lane = 0; lane < 32; ++lane) {
            const int partner = lane ^ mask;
            arg_better(next_v[static_cast<size_t>(lane)], next_i[static_cast<size_t>(lane)],
                       mv[static_cast<size_t>(partner)], mi[static_cast<size_t>(partner)]);
        }
        mv = next_v;
        mi = next_i;
    }
}

int argmax_scalar_ref(const float* r, int V) {
    float bv = kInitNeg;
    int bi = 0;
    for (int i = 0; i < V; ++i) {
        if (r[i] > bv) {
            bv = r[i];
            bi = i;
        }
    }
    return bi;
}

int sim_k_argmax_par_w32(const float* r, int V) {
    const int nb = std::min(kArgNb, std::max(1, (V + 2559) / 2560));
    const int V4 = V >> 2;
    const int per_block4 = (V4 + nb - 1) / nb;

    std::array<float, kArgNb> g_arg_v{};
    std::array<int, kArgNb> g_arg_i{};

    for (int b = 0; b < nb; ++b) {
        const int lo4 = b * per_block4;
        const int hi4 = std::min(V4, lo4 + per_block4);

        std::array<float, kArgThr / 32> sv{};
        std::array<int, kArgThr / 32> si{};

        for (int w = 0; w < kArgThr / 32; ++w) {
            std::array<float, 32> wv{};
            std::array<int, 32> wi{};
            for (int lane = 0; lane < 32; ++lane) {
                const int tid = w * 32 + lane;
                float bv = kInitNeg;
                int bi = 0;
                constexpr int kStride2 = kArgThr * 2;
                int i4 = lo4 + tid;
                for (; i4 + kArgThr < hi4; i4 += kStride2) {
                    const int base0 = i4 << 2;
                    if (r[base0 + 0] > bv) { bv = r[base0 + 0]; bi = base0 + 0; }
                    if (r[base0 + 1] > bv) { bv = r[base0 + 1]; bi = base0 + 1; }
                    if (r[base0 + 2] > bv) { bv = r[base0 + 2]; bi = base0 + 2; }
                    if (r[base0 + 3] > bv) { bv = r[base0 + 3]; bi = base0 + 3; }
                    const int base1 = (i4 + kArgThr) << 2;
                    if (r[base1 + 0] > bv) { bv = r[base1 + 0]; bi = base1 + 0; }
                    if (r[base1 + 1] > bv) { bv = r[base1 + 1]; bi = base1 + 1; }
                    if (r[base1 + 2] > bv) { bv = r[base1 + 2]; bi = base1 + 2; }
                    if (r[base1 + 3] > bv) { bv = r[base1 + 3]; bi = base1 + 3; }
                }
                for (; i4 < hi4; i4 += kArgThr) {
                    const int base = i4 << 2;
                    if (r[base + 0] > bv) { bv = r[base + 0]; bi = base + 0; }
                    if (r[base + 1] > bv) { bv = r[base + 1]; bi = base + 1; }
                    if (r[base + 2] > bv) { bv = r[base + 2]; bi = base + 2; }
                    if (r[base + 3] > bv) { bv = r[base + 3]; bi = base + 3; }
                }
                if (b == nb - 1) {
                    for (int i = (V4 << 2) + tid; i < V; i += kArgThr) {
                        if (r[i] > bv) { bv = r[i]; bi = i; }
                    }
                }
                wv[static_cast<size_t>(lane)] = bv;
                wi[static_cast<size_t>(lane)] = bi;
            }
            sim_w32_reduce_argmax(wv, wi);
            sv[static_cast<size_t>(w)] = wv[0];
            si[static_cast<size_t>(w)] = wi[0];
        }

        // Warp 0 reduces the 8 warp results via w32_reduce_argmax8
        std::array<float, 32> mv{};
        std::array<int, 32> mi{};
        for (int lane = 0; lane < 32; ++lane) {
            mv[static_cast<size_t>(lane)] = lane < (kArgThr / 32) ? sv[static_cast<size_t>(lane)] : kInitNeg;
            mi[static_cast<size_t>(lane)] = lane < (kArgThr / 32) ? si[static_cast<size_t>(lane)] : 0;
        }
        sim_w32_reduce_argmax8(mv, mi);
        if (nb == 1) return mi[0];
        g_arg_v[static_cast<size_t>(b)] = mv[0];
        g_arg_i[static_cast<size_t>(b)] = mi[0];
    }

    // Last block merges nb partials via warp 0 + w32_reduce_argmax
    std::array<float, 32> fv{};
    std::array<int, 32> fi{};
    for (int lane = 0; lane < 32; ++lane) {
        float v = kInitNeg;
        int i = 0;
        for (int k = lane; k < nb; k += 32) {
            arg_better(v, i, g_arg_v[static_cast<size_t>(k)], g_arg_i[static_cast<size_t>(k)]);
        }
        fv[static_cast<size_t>(lane)] = v;
        fi[static_cast<size_t>(lane)] = i;
    }
    sim_w32_reduce_argmax(fv, fi);
    return fi[0];
}

void test_wave32_argmax_parity() {
    std::mt19937 rng(0xA96A49u);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float pos_inf = std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    // Deterministic edge-case sizes (covering V < 4, V % 4 != 0, nb == 1, nb == 2, nb == 60..64)
    const std::array<int, 16> fixed_sizes = {
        1, 2, 3, 4, 5, 7, 31, 33, 255, 257, 1023, 2560, 2561, 4097, 8195, 16387};

    auto verify_vec = [](const std::vector<float>& vec, const char* tag) {
        const int V = static_cast<int>(vec.size());
        const int ref = argmax_scalar_ref(vec.data(), V);
        const int got = sim_k_argmax_par_w32(vec.data(), V);
        if (ref != got) {
            std::fprintf(stderr, "FAIL: wave32 argmax mismatch (%s, V=%d): ref=%d got=%d\n",
                tag, V, ref, got);
            std::exit(1);
        }
    };

    for (int V : fixed_sizes) {
        verify_vec(std::vector<float>(static_cast<size_t>(V), neg_inf), "all_neg_inf");
        verify_vec(std::vector<float>(static_cast<size_t>(V), qnan), "all_nan");
        verify_vec(std::vector<float>(static_cast<size_t>(V), kInitNeg), "all_init_neg");
        verify_vec(std::vector<float>(static_cast<size_t>(V), 3.25f), "all_tie");

        // Tie between tail and earlier index, and unique max in scalar tail
        std::vector<float> tail_max(static_cast<size_t>(V), -5.0f);
        tail_max.back() = 9.5f;
        verify_vec(tail_max, "tail_unique_max");

        if (V >= 2) {
            std::vector<float> tie_mid_tail(static_cast<size_t>(V), -5.0f);
            tie_mid_tail[static_cast<size_t>(V / 2)] = 9.5f;
            tie_mid_tail.back() = 9.5f;
            verify_vec(tie_mid_tail, "tie_mid_and_tail");

            std::vector<float> nan_and_pos_inf(static_cast<size_t>(V), qnan);
            nan_and_pos_inf[static_cast<size_t>(V - 1)] = pos_inf;
            nan_and_pos_inf[static_cast<size_t>(V / 3)] = pos_inf;
            verify_vec(nan_and_pos_inf, "nan_and_pos_inf_tie");
        }
    }

    // 5,000 randomized vectors including exact ties, -inf, NaN, and non-multiple-of-4 V
    constexpr int kNumRandomVectors = 5000;
    std::uniform_int_distribution<int> mode_dist(0, 4);
    std::uniform_int_distribution<int> size_small_dist(1, 515);
    std::uniform_int_distribution<int> size_med_dist(2555, 6200);
    std::uniform_real_distribution<float> val_dist(-50.0f, 50.0f);

    std::vector<float> vec;
    for (int t = 0; t < kNumRandomVectors; ++t) {
        const int V = (t % 5 == 0) ? size_med_dist(rng) : size_small_dist(rng);
        vec.resize(static_cast<size_t>(V));
        const int mode = mode_dist(rng);

        for (int i = 0; i < V; ++i) {
            const uint32_t r = rng() & 63u;
            if (mode == 0 && r < 8u) {
                vec[static_cast<size_t>(i)] = qnan;
            } else if (mode == 1 && r < 12u) {
                vec[static_cast<size_t>(i)] = neg_inf;
            } else if (mode == 2) {
                // Heavy exact ties (quantized to 0.5 steps)
                vec[static_cast<size_t>(i)] = static_cast<float>(static_cast<int>(rng() % 16u) - 8) * 0.5f;
            } else if (mode == 3 && r == 0u) {
                vec[static_cast<size_t>(i)] = pos_inf;
            } else if (mode == 4 && r < 4u) {
                vec[static_cast<size_t>(i)] = (r & 1u) ? qnan : neg_inf;
            } else {
                vec[static_cast<size_t>(i)] = val_dist(rng);
            }
        }
        // Inject explicit multi-way exact ties at random positions (including tail)
        if (t % 3 == 0 && V >= 4) {
            const float peak = 77.25f;
            vec[static_cast<size_t>(rng() % static_cast<uint32_t>(V))] = peak;
            vec[static_cast<size_t>(rng() % static_cast<uint32_t>(V))] = peak;
            vec[static_cast<size_t>(V - 1)] = peak;
        }
        verify_vec(vec, "randomized");
    }

    // Large vocab sanity check (152064 and 152067, hitting nb = 60 blocks)
    for (int V : {152064, 152067}) {
        vec.resize(static_cast<size_t>(V));
        for (int i = 0; i < V; ++i) vec[static_cast<size_t>(i)] = val_dist(rng);
        vec[12345] = 100.0f;
        vec[V - 1] = 100.0f;  // exact tie with tail: index 12345 must win
        verify_vec(vec, "large_vocab_tie");
        vec[V - 1] = 101.0f;  // unique max in tail: index V-1 must win
        verify_vec(vec, "large_vocab_tail_max");
    }

    std::printf("[PASS] wave32 float4 + butterfly argmax parity: %d randomized + edge/large-vocab vectors verified\n",
        kNumRandomVectors);
}

}  // namespace

int main() {
    test_apply_pen_window_parity();
    benchmark_apply_pen_window();
    test_wave32_argmax_parity();
    return 0;
}
