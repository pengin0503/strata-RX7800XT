// Host verification test for engine/src/q4lite/swift_decode_gdn_qsa_gfx1101.hpp
// Session 11 Part 16 — Track 5 (STRATA_SWIFT_DEC_GDN_QSA_W2=0|1).
//
// Verifies:
//   1. STRATA_SWIFT_DEC_GDN_QSA_W2 default=0 semantics.
//   2. T in {1, 2, 4, 6} GDN fused-register float4 state recurrence parity vs step-by-step
//      scalar reference (both output oc and final state S, plus write_state=false non-mutating mode).
//   3. Single HBM state load & single writeback traffic accounting (T x reduction for T=2..6).
//   4. Wave32 DPP online-softmax partial merge exactness vs FP64 reference, including:
//      - standard random logits
//      - -inf and -FLT_MAX masked slots (partial and all-masked)
//      - large logit offsets (+800, -800, +1e4)
//      - multi-component vec reduction (head dim 256).

#include "engine/src/q4lite/swift_decode_gdn_qsa_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace w2 = strata::q4lite::swift_dec_w2;

namespace {

void test_env_default_zero() {
    unsetenv("STRATA_SWIFT_DEC_GDN_QSA_W2");
    assert(!w2::swift_dec_gdn_qsa_w2_enabled());

    setenv("STRATA_SWIFT_DEC_GDN_QSA_W2", "0", 1);
    assert(!w2::swift_dec_gdn_qsa_w2_enabled());

    setenv("STRATA_SWIFT_DEC_GDN_QSA_W2", "1", 1);
    assert(w2::swift_dec_gdn_qsa_w2_enabled());

    setenv("STRATA_SWIFT_DEC_GDN_QSA_W2", "2", 1);
    assert(!w2::swift_dec_gdn_qsa_w2_enabled());

    unsetenv("STRATA_SWIFT_DEC_GDN_QSA_W2");
    std::printf("[PASS] env gate STRATA_SWIFT_DEC_GDN_QSA_W2 default=0\n");
}

void gdn_step_by_step_scalar_ref(
    std::vector<double>& state_d,
    const std::vector<float>& hbuf,
    int C,
    const std::vector<float>& gate,
    const std::vector<float>& beta,
    std::vector<double>& out_oc_d,
    int h_k,
    int h_v,
    int T,
    bool grouped) {
    constexpr int S = w2::kGdnHeadDim;
    const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(S));
    const int qk = S * h_k;

    for (int t = 0; t < T; ++t) {
        const float* ht = hbuf.data() + static_cast<std::size_t>(t) * C;
        for (int head = 0; head < h_v; ++head) {
            const int qh = grouped ? (head / (h_v / h_k)) : (head % h_k);
            const double g = std::exp(static_cast<double>(gate[t * h_v + head]));
            const double bt = static_cast<double>(beta[t * h_v + head]);
            for (int col = 0; col < S; ++col) {
                double kv = 0.0;
                for (int r = 0; r < S; ++r) {
                    const std::size_t off = (static_cast<std::size_t>(r) * h_v + head) * S + col;
                    kv += state_d[off] * static_cast<double>(ht[qk + qh * S + r]);
                }
                const double v = static_cast<double>(ht[2 * qk + head * S + col]);
                const double delta = (v - g * kv) * bt;
                double o = 0.0;
                for (int r = 0; r < S; ++r) {
                    const std::size_t off = (static_cast<std::size_t>(r) * h_v + head) * S + col;
                    const double s_new = g * state_d[off] + static_cast<double>(ht[qk + qh * S + r]) * delta;
                    state_d[off] = s_new;
                    o += s_new * static_cast<double>(ht[qh * S + r]);
                }
                out_oc_d[(static_cast<std::size_t>(t) * h_v + head) * S + col] = o * inv_sqrt_s;
            }
        }
    }
}

void test_gdn_t26_parity() {
    constexpr int S = w2::kGdnHeadDim;
    constexpr int h_k = 2;
    constexpr int h_v = 4;
    constexpr int C = 2 * h_k * S + h_v * S;

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> gd(-1.5f, -0.05f);
    std::uniform_real_distribution<float> bd(0.05f, 0.95f);

    const int ts[] = {1, 2, 4, 6};
    for (int T : ts) {
        std::vector<float> state_init(static_cast<std::size_t>(S) * h_v * S);
        for (float& x : state_init) x = nd(rng);

        std::vector<float> hbuf(static_cast<std::size_t>(T) * C);
        for (float& x : hbuf) x = nd(rng);

        // Normalize q and k per head to match real GDN pre-step contract.
        for (int t = 0; t < T; ++t) {
            float* ht = hbuf.data() + static_cast<std::size_t>(t) * C;
            for (int qk_h = 0; qk_h < 2 * h_k; ++qk_h) {
                float ss = 0.0f;
                for (int r = 0; r < S; ++r) ss += ht[qk_h * S + r] * ht[qk_h * S + r];
                const float inv = 1.0f / std::sqrt(ss + 1e-6f);
                for (int r = 0; r < S; ++r) ht[qk_h * S + r] *= inv;
            }
        }

        std::vector<float> gate(static_cast<std::size_t>(T) * h_v);
        std::vector<float> beta(static_cast<std::size_t>(T) * h_v);
        for (float& x : gate) x = gd(rng);
        for (float& x : beta) x = bd(rng);

        // FP64 step-by-step reference.
        std::vector<double> state_ref(state_init.begin(), state_init.end());
        std::vector<double> oc_ref(static_cast<std::size_t>(T) * h_v * S, 0.0);
        gdn_step_by_step_scalar_ref(state_ref, hbuf, C, gate, beta, oc_ref, h_k, h_v, T, /*grouped=*/true);

        // Fused-register vec4 implementation (commit mode).
        std::vector<float> state_w2 = state_init;
        std::vector<float> oc_w2(static_cast<std::size_t>(T) * h_v * S, 0.0f);
        int reads_per_head = 0, writes_per_head = 0;
        w2::gdn_decode_t26_vec4_state_host(
            state_w2.data(), hbuf.data(), C, gate.data(), beta.data(), oc_w2.data(),
            h_k, h_v, T, /*grouped=*/true, /*write_state=*/true,
            &reads_per_head, &writes_per_head);

        // Traffic check: S loaded ONCE and written ONCE per head regardless of T.
        assert(reads_per_head == S * S);
        assert(writes_per_head == S * S);

        double max_oc_err = 0.0;
        for (std::size_t i = 0; i < oc_w2.size(); ++i) {
            const double err = std::abs(static_cast<double>(oc_w2[i]) - oc_ref[i]);
            if (err > max_oc_err) max_oc_err = err;
        }
        double max_st_err = 0.0;
        for (std::size_t i = 0; i < state_w2.size(); ++i) {
            const double err = std::abs(static_cast<double>(state_w2[i]) - state_ref[i]);
            if (err > max_st_err) max_st_err = err;
        }
        assert(max_oc_err < 1e-6);
        assert(max_st_err < 1e-6);

        // Verify non-mutating mode (write_state=false).
        std::vector<float> state_ro = state_init;
        std::vector<float> oc_ro(static_cast<std::size_t>(T) * h_v * S, 0.0f);
        int reads_ro = 0, writes_ro = 0;
        w2::gdn_decode_t26_vec4_state_host(
            state_ro.data(), hbuf.data(), C, gate.data(), beta.data(), oc_ro.data(),
            h_k, h_v, T, /*grouped=*/true, /*write_state=*/false,
            &reads_ro, &writes_ro);
        assert(reads_ro == S * S && writes_ro == 0);
        for (std::size_t i = 0; i < state_ro.size(); ++i) assert(state_ro[i] == state_init[i]);
        for (std::size_t i = 0; i < oc_ro.size(); ++i) assert(oc_ro[i] == oc_w2[i]);

        std::printf("[PASS] GDN T=%d vec4 fused-register parity: max_oc_err=%.3e max_st_err=%.3e reads=1x writes=1x\n",
                    T, max_oc_err, max_st_err);
    }
}

void test_qsa_dpp_online_softmax_merge() {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> ld(-6.0f, 6.0f);
    std::uniform_real_distribution<float> vd(-2.0f, 2.0f);
    std::uniform_real_distribution<float> pos(0.2f, 5.0f);

    // Helper: compare Wave32 DPP pair-merge against exact FP64 merge.
    auto check_case = [](const char* name, const w2::OnlineSoftmaxPartial lanes[w2::kWave32]) {
        double m_ref = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < w2::kWave32; ++i) {
            if (!w2::is_masked_max(lanes[i].m) && lanes[i].l > 0.0f && std::isfinite(lanes[i].l)) {
                if (lanes[i].m > m_ref) m_ref = lanes[i].m;
            }
        }
        double l_ref = 0.0, acc_ref = 0.0;
        if (std::isfinite(m_ref)) {
            for (int i = 0; i < w2::kWave32; ++i) {
                if (!w2::is_masked_max(lanes[i].m) && lanes[i].l > 0.0f && std::isfinite(lanes[i].l)) {
                    const double w = std::exp(static_cast<double>(lanes[i].m) - m_ref);
                    l_ref += static_cast<double>(lanes[i].l) * w;
                    acc_ref += static_cast<double>(lanes[i].acc) * w;
                }
            }
        }
        const w2::OnlineSoftmaxPartial got = w2::qsa_decode_dpp_reduce_w32_host(lanes);
        const float got_out = w2::online_softmax_finalize(got);
        const double ref_out = (l_ref > 0.0) ? (acc_ref / l_ref) : 0.0;
        assert(std::isfinite(got_out));
        const double err = std::abs(static_cast<double>(got_out) - ref_out);
        assert(err < 1e-5);
        std::printf("[PASS] QSA DPP online-softmax %-24s err=%.3e got=%.6f ref=%.6f\n",
                    name, err, got_out, ref_out);
    };

    // Case 1: random logits
    {
        w2::OnlineSoftmaxPartial lanes[w2::kWave32];
        for (int i = 0; i < w2::kWave32; ++i) {
            const float l = pos(rng);
            lanes[i] = {ld(rng), l, vd(rng) * l};
        }
        check_case("random", lanes);
    }

    // Case 2: mixed -inf and -FLT_MAX masked slots
    {
        w2::OnlineSoftmaxPartial lanes[w2::kWave32];
        for (int i = 0; i < w2::kWave32; ++i) {
            if (i % 3 == 0) lanes[i] = {neg_inf, 0.0f, 0.0f};
            else if (i % 5 == 0) lanes[i] = {w2::kNegInfSentinel, 0.0f, 123.0f};
            else {
                const float l = pos(rng);
                lanes[i] = {ld(rng), l, vd(rng) * l};
            }
        }
        check_case("mixed_masked", lanes);
    }

    // Case 3: all masked (-inf / -FLT_MAX)
    {
        w2::OnlineSoftmaxPartial lanes[w2::kWave32];
        for (int i = 0; i < w2::kWave32; ++i) {
            lanes[i] = {(i & 1) ? neg_inf : w2::kNegInfSentinel, 0.0f, 0.0f};
        }
        const w2::OnlineSoftmaxPartial got = w2::qsa_decode_dpp_reduce_w32_host(lanes);
        assert(w2::is_masked_max(got.m));
        assert(got.l == 0.0f);
        assert(w2::online_softmax_finalize(got) == 0.0f);
        std::printf("[PASS] QSA DPP online-softmax %-24s (zero, no NaN)\n", "all_masked");
    }

    // Case 4: large logit offsets (+800, -800, +1e4)
    const float offsets[] = {800.0f, -800.0f, 10000.0f};
    for (float off : offsets) {
        w2::OnlineSoftmaxPartial lanes[w2::kWave32];
        for (int i = 0; i < w2::kWave32; ++i) {
            const float l = pos(rng);
            lanes[i] = {off + ld(rng), l, vd(rng) * l};
        }
        char label[32];
        std::snprintf(label, sizeof(label), "offset_%+.0f", off);
        check_case(label, lanes);
    }

    // Case 5: multi-component vec reduction (head dim 256)
    {
        constexpr int kHD = 256;
        float m_lanes[w2::kWave32];
        float l_lanes[w2::kWave32];
        std::vector<float> acc_lanes(static_cast<std::size_t>(w2::kWave32) * kHD);
        for (int i = 0; i < w2::kWave32; ++i) {
            if (i % 4 == 0) {
                m_lanes[i] = neg_inf;
                l_lanes[i] = 0.0f;
                for (int d = 0; d < kHD; ++d) acc_lanes[i * kHD + d] = 999.0f;
            } else {
                m_lanes[i] = 800.0f + ld(rng);
                l_lanes[i] = pos(rng);
                for (int d = 0; d < kHD; ++d) acc_lanes[i * kHD + d] = vd(rng) * l_lanes[i];
            }
        }
        std::vector<float> out_norm(kHD, 0.0f);
        float out_m = 0.0f, out_l = 0.0f;
        w2::qsa_decode_dpp_reduce_w32_vec_host(m_lanes, l_lanes, acc_lanes.data(), kHD, out_norm.data(), &out_m, &out_l);

        double m_ref = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < w2::kWave32; ++i) {
            if (!w2::is_masked_max(m_lanes[i]) && l_lanes[i] > 0.0f && m_lanes[i] > m_ref) m_ref = m_lanes[i];
        }
        double l_ref = 0.0;
        for (int i = 0; i < w2::kWave32; ++i) {
            if (!w2::is_masked_max(m_lanes[i]) && l_lanes[i] > 0.0f) {
                l_ref += static_cast<double>(l_lanes[i]) * std::exp(static_cast<double>(m_lanes[i]) - m_ref);
            }
        }
        double max_err = 0.0;
        for (int d = 0; d < kHD; ++d) {
            double acc_ref = 0.0;
            for (int i = 0; i < w2::kWave32; ++i) {
                if (!w2::is_masked_max(m_lanes[i]) && l_lanes[i] > 0.0f) {
                    acc_ref += static_cast<double>(acc_lanes[i * kHD + d]) *
                               std::exp(static_cast<double>(m_lanes[i]) - m_ref);
                }
            }
            const double err = std::abs(static_cast<double>(out_norm[d]) - (acc_ref / l_ref));
            if (err > max_err) max_err = err;
        }
        assert(std::isfinite(out_m) && std::isfinite(out_l) && out_l > 0.0f);
        assert(max_err < 1e-5);
        std::printf("[PASS] QSA DPP online-softmax vec_hd256               max_err=%.3e\n", max_err);
    }
}

}  // namespace

int main() {
    test_env_default_zero();
    test_gdn_t26_parity();
    test_qsa_dpp_online_softmax_merge();
    std::printf("ALL TRACK 5 HOST TESTS PASSED\n");
    return 0;
}
