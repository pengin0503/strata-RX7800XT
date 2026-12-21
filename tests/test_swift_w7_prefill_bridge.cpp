#include "../engine/src/prefill/swift_w7_prefill_callsite_bridge_gfx1101.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace w5 = strata::prefill::wmma_asm_w5;
namespace w6 = strata::prefill::gdn_kvq_asm_w6;
namespace w7 = strata::prefill::w7_bridge;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", name);
    }
}

uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

float lcg_uniform(uint32_t& s, float lo, float hi) {
    const float u = static_cast<float>(lcg_next(s) >> 8) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

void scalar_rmsnorm_f64(const float* in, const float* w, int dim, float eps, std::vector<double>& out) {
    double ss = 0.0;
    for (int i = 0; i < dim; ++i) {
        const double x = in[i];
        ss += x * x;
    }
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(dim) + static_cast<double>(eps));
    out.resize(static_cast<std::size_t>(dim));
    for (int i = 0; i < dim; ++i) {
        const double wt = w ? static_cast<double>(w[i]) : 1.0;
        out[static_cast<std::size_t>(i)] = static_cast<double>(in[i]) * inv * wt;
    }
}

void scalar_rope_f64(std::vector<double>& v, int head_dim, int pos, float theta) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = 1.0 / std::pow(static_cast<double>(theta),
                                           static_cast<double>(2 * i) / static_cast<double>(head_dim));
        const double angle = static_cast<double>(pos) * freq;
        const double c = std::cos(angle);
        const double s = std::sin(angle);
        const double x0 = v[static_cast<std::size_t>(2 * i)];
        const double x1 = v[static_cast<std::size_t>(2 * i + 1)];
        v[static_cast<std::size_t>(2 * i)]     = x0 * c - x1 * s;
        v[static_cast<std::size_t>(2 * i + 1)] = x0 * s + x1 * c;
    }
}

void test_contracts_and_env() {
    check(w7::kW7MaxScratchBytes == 0, "SCR == 0 B contract");
    check(w7::kW7MaxLdsBytes <= 32768, "LDS <= 32 KB contract");
    check(w7::kW7PingPongTotalLdsBytes <= 32768, "4-stage ping-pong LDS <= 32 KB");
    check(w7::kNativeH11pBridgeContractW7.is_valid(), "native_h11p bridge contract valid");
    check(w7::kGdnKvqBridgeContractW7.is_valid(), "gdn/kvq bridge contract valid");

    check(w7::parse_swift_w7_prefill_wire_env(nullptr), "env nullptr defaults ON");
    check(w7::parse_swift_w7_prefill_wire_env(""), "env empty defaults ON");
    check(w7::parse_swift_w7_prefill_wire_env("1"), "env '1' ON");
    check(w7::parse_swift_w7_prefill_wire_env("true"), "env 'true' ON");
    check(!w7::parse_swift_w7_prefill_wire_env("0"), "env '0' OFF");
    check(w7::parse_swift_w7_prefill_wire_env("00"), "env '00' stays ON");

    // Live env kill-switch test.
    unsetenv("STRATA_SWIFT_W7_PREFILL_WIRE");
    check(w7::swift_w7_prefill_wire_enabled_uncached(), "unsetenv -> enabled");
    setenv("STRATA_SWIFT_W7_PREFILL_WIRE", "0", 1);
    check(!w7::swift_w7_prefill_wire_enabled_uncached(), "setenv 0 -> disabled");
    check(!w7::w7_should_use_wmma_prefill_w5(16, 16, 64, w7::swift_w7_prefill_wire_enabled_uncached()),
          "WMMA predicate respects kill-switch");
    check(!w7::w7_should_use_gdn_chunk64_w6(64, 32, 32, w7::swift_w7_prefill_wire_enabled_uncached()),
          "GDN chunk-64 predicate respects kill-switch");
    check(!w7::w7_should_use_fused_kvq8_w6(16, 64, w7::swift_w7_prefill_wire_enabled_uncached()),
          "KVQ8 predicate respects kill-switch");
    setenv("STRATA_SWIFT_W7_PREFILL_WIRE", "1", 1);
    check(w7::swift_w7_prefill_wire_enabled_uncached(), "setenv 1 -> enabled");
    check(w7::w7_should_use_wmma_prefill_w5(16, 16, 64, w7::swift_w7_prefill_wire_enabled_uncached()),
          "WMMA predicate ON when flag=1");
    check(w7::w7_should_use_gdn_chunk64_w6(64, 32, 32, w7::swift_w7_prefill_wire_enabled_uncached()),
          "GDN chunk-64 predicate ON when flag=1");
    check(w7::w7_should_use_fused_kvq8_w6(16, 64, w7::swift_w7_prefill_wire_enabled_uncached()),
          "KVQ8 predicate ON when flag=1");
    unsetenv("STRATA_SWIFT_W7_PREFILL_WIRE");
}

void test_wmma_pingpong_parity() {
    uint32_t rng = 0xC0FFEE11u;
    constexpr int K = 64;
    std::vector<uint16_t> a(16 * K), b(16 * K);
    float c_init[w5::kWmmaTileElems];
    float c_got[w5::kWmmaTileElems];
    double c_ref[w5::kWmmaTileElems];

    for (auto& x : a) x = w5::f32_to_fp16_bits(lcg_uniform(rng, -1.0f, 1.0f));
    for (auto& x : b) x = w5::f32_to_fp16_bits(lcg_uniform(rng, -1.0f, 1.0f));
    for (int i = 0; i < w5::kWmmaTileElems; ++i) {
        c_init[i] = lcg_uniform(rng, -0.5f, 0.5f);
        c_got[i] = c_init[i];
        c_ref[i] = static_cast<double>(c_init[i]);
    }

    // Kill-switch check on single-tile and ping-pong dispatch.
    check(!w7::w7_wmma_prefill_pingpong_k_dispatch(a.data(), b.data(), K, c_got, false),
          "WMMA ping-pong dispatch returns false when disabled");
    check(!w7::w7_wmma_prefill_tile_dispatch(a.data(), b.data(), c_got, true, 0, false),
          "WMMA single-tile dispatch returns false when disabled");

    const bool ok = w7::w7_wmma_prefill_pingpong_k_dispatch(a.data(), b.data(), K, c_got, true);
    check(ok, "WMMA ping-pong dispatch returns true when enabled");

    double max_abs_err = 0.0;
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            double acc = c_ref[m * 16 + n];
            for (int k = 0; k < K; ++k) {
                const double av = static_cast<double>(w5::fp16_bits_to_f32(a[m * K + k]));
                const double bv = static_cast<double>(w5::fp16_bits_to_f32(b[n * K + k]));
                acc += av * bv;
            }
            const double err = std::fabs(static_cast<double>(c_got[m * 16 + n]) - acc);
            if (err > max_abs_err) max_abs_err = err;
        }
    }
    std::printf("[METRIC] wmma_pingpong_16x16x64 max_abs_err=%.3e\n", max_abs_err);
    check(max_abs_err < 1e-5, "WMMA 4-stage ping-pong parity < 1e-5 vs FP64");

    // Verify 4-stage ping-pong index wraps cleanly modulo 4.
    check(w7::w7_pingpong_stage_idx(0) == 0 && w7::w7_pingpong_stage_idx(1) == 1 &&
          w7::w7_pingpong_stage_idx(2) == 2 && w7::w7_pingpong_stage_idx(3) == 3 &&
          w7::w7_pingpong_stage_idx(4) == 0 && w7::w7_pingpong_stage_idx(7) == 3,
          "ping-pong stage index wraps mod 4");
}

void test_gdn_chunk64_parity() {
    uint32_t rng = 0xBADC0DE2u;
    constexpr int T = 64;
    constexpr int DK = 32;
    constexpr int DV = 32;

    std::vector<float> q(T * DK), k(T * DK), v(T * DV), g(T), h_init(DK * DV);
    std::vector<float> y_got(T * DV, 0.0f), scores(T * T, -1.0f);
    std::vector<double> y_ref(T * DV, 0.0);

    for (auto& x : q) x = w5::fp16_bits_to_f32(w5::f32_to_fp16_bits(lcg_uniform(rng, -0.4f, 0.4f)));
    for (auto& x : k) x = w5::fp16_bits_to_f32(w5::f32_to_fp16_bits(lcg_uniform(rng, -0.4f, 0.4f)));
    for (auto& x : v) x = lcg_uniform(rng, -0.5f, 0.5f);
    for (auto& x : g) x = lcg_uniform(rng, -0.08f, -0.005f);
    for (auto& x : h_init) x = lcg_uniform(rng, -0.2f, 0.2f);

    w6::GdnWmmaChunk64Stats st{};
    check(!w7::w7_gdn_chunk64_causal_dispatch(
              q.data(), k.data(), v.data(), g.data(), h_init.data(),
              y_got.data(), T, DK, DV, scores.data(), &st, false),
          "GDN chunk-64 dispatch returns false when disabled");

    const bool ok = w7::w7_gdn_chunk64_causal_dispatch(
        q.data(), k.data(), v.data(), g.data(), h_init.data(),
        y_got.data(), T, DK, DV, scores.data(), &st, true);
    check(ok, "GDN chunk-64 dispatch returns true when enabled");
    check(st.executed_tiles == 10, "GDN chunk-64 executes 10 lower-triangular tiles");
    check(st.skipped_tiles == 6, "GDN chunk-64 skips 6 upper-triangular tiles");
    check(st.extra_lds_bytes == 0 && st.scratch_bytes == 0, "GDN chunk-64 extra_lds==0 & SCR==0");

    // Verify strict upper triangle of causal scores is zero.
    bool upper_zero = true;
    for (int i = 0; i < T; ++i) {
        for (int j = i + 1; j < T; ++j) {
            if (scores[i * T + j] != 0.0f) upper_zero = false;
        }
    }
    check(upper_zero, "GDN chunk-64 upper-triangular scores strictly zero");

    w6::gdn_chunk64_sequential_fp64_ref(
        q.data(), k.data(), v.data(), g.data(), h_init.data(),
        y_ref.data(), T, DK, DV);

    double max_abs_err = 0.0;
    for (int i = 0; i < T * DV; ++i) {
        const double err = std::fabs(static_cast<double>(y_got[i]) - y_ref[i]);
        if (err > max_abs_err) max_abs_err = err;
    }
    std::printf("[METRIC] gdn_chunk64_causal max_abs_err=%.3e tiles=%d/%d\n",
                max_abs_err, st.executed_tiles, st.executed_tiles + st.skipped_tiles);
    check(max_abs_err < 1e-4, "GDN chunk-64 causal parity < 1e-4 vs FP64 sequential");

    // NaN/Inf/subnormal guard check.
    q[0] = std::numeric_limits<float>::quiet_NaN();
    g[1] = std::numeric_limits<float>::infinity();
    g[2] = 1e-42f;  // subnormal
    w6::GdnWmmaChunk64Stats st_nan{};
    const bool ok_nan = w7::w7_gdn_chunk64_causal_dispatch(
        q.data(), k.data(), v.data(), g.data(), h_init.data(),
        y_got.data(), T, DK, DV, nullptr, &st_nan, true);
    bool all_finite = ok_nan && st_nan.clamped_count > 0;
    for (float val : y_got) {
        if (!std::isfinite(val)) all_finite = false;
    }
    check(all_finite, "GDN chunk-64 NaN/Inf/subnormal guard keeps outputs finite");
}

void test_fused_kvq8_parity() {
    uint32_t rng = 0x51A7F00Du;
    constexpr int T = 8;
    constexpr int NQ = 4;
    constexpr int NKV = 2;
    constexpr int HD = 64;
    constexpr int BPH = HD / w6::kQ8BlockElems;
    constexpr int POS0 = 17;
    constexpr float EPS = 1e-5f;
    constexpr float THETA = 10000.0f;

    std::vector<float> q_in(T * NQ * HD), k_in(T * NKV * HD), v_in(T * NKV * HD);
    std::vector<float> qw(HD), kw(HD);
    std::vector<float> q_out(T * NQ * HD, 0.0f);
    std::vector<w6::Q8_0Block> k_q8(T * NKV * BPH), v_q8(T * NKV * BPH);

    for (auto& x : q_in) x = lcg_uniform(rng, -2.0f, 2.0f);
    for (auto& x : k_in) x = lcg_uniform(rng, -2.0f, 2.0f);
    for (auto& x : v_in) x = lcg_uniform(rng, -2.0f, 2.0f);
    for (auto& x : qw) x = lcg_uniform(rng, 0.5f, 1.5f);
    for (auto& x : kw) x = lcg_uniform(rng, 0.5f, 1.5f);

    check(!w7::w7_fused_qknorm_rope_kvq8_dispatch(
              q_in.data(), k_in.data(), v_in.data(), qw.data(), kw.data(),
              q_out.data(), k_q8.data(), v_q8.data(),
              T, NQ, NKV, HD, POS0, EPS, THETA, nullptr, false),
          "Fused QK-RMSNorm+RoPE+KVQ8 dispatch returns false when disabled");

    int clamped = 0;
    const bool ok = w7::w7_fused_qknorm_rope_kvq8_dispatch(
        q_in.data(), k_in.data(), v_in.data(), qw.data(), kw.data(),
        q_out.data(), k_q8.data(), v_q8.data(),
        T, NQ, NKV, HD, POS0, EPS, THETA, &clamped, true);
    check(ok, "Fused QK-RMSNorm+RoPE+KVQ8 dispatch returns true when enabled");

    double q_max_err = 0.0;
    double k_max_err = 0.0;
    double v_max_err = 0.0;
    std::vector<double> tmp;
    float deq[w6::kQ8BlockElems];

    for (int t = 0; t < T; ++t) {
        const int pos = POS0 + t;
        for (int h = 0; h < NQ; ++h) {
            const std::size_t off = static_cast<std::size_t>((t * NQ + h) * HD);
            scalar_rmsnorm_f64(&q_in[off], qw.data(), HD, EPS, tmp);
            scalar_rope_f64(tmp, HD, pos, THETA);
            for (int d = 0; d < HD; ++d) {
                const double e = std::fabs(static_cast<double>(q_out[off + d]) - tmp[static_cast<std::size_t>(d)]);
                if (e > q_max_err) q_max_err = e;
            }
        }
        for (int h = 0; h < NKV; ++h) {
            const std::size_t off = static_cast<std::size_t>((t * NKV + h) * HD);
            scalar_rmsnorm_f64(&k_in[off], kw.data(), HD, EPS, tmp);
            scalar_rope_f64(tmp, HD, pos, THETA);
            const std::size_t boff = static_cast<std::size_t>((t * NKV + h) * BPH);
            for (int b = 0; b < BPH; ++b) {
                w6::q8_0_dequantize_group32_w6(&k_q8[boff + b], deq);
                for (int j = 0; j < w6::kQ8BlockElems; ++j) {
                    const int d = b * w6::kQ8BlockElems + j;
                    const double e = std::fabs(static_cast<double>(deq[j]) - tmp[static_cast<std::size_t>(d)]);
                    if (e > k_max_err) k_max_err = e;
                }
            }
            for (int b = 0; b < BPH; ++b) {
                w6::q8_0_dequantize_group32_w6(&v_q8[boff + b], deq);
                for (int j = 0; j < w6::kQ8BlockElems; ++j) {
                    const int d = b * w6::kQ8BlockElems + j;
                    const double e = std::fabs(static_cast<double>(deq[j]) - static_cast<double>(v_in[off + d]));
                    if (e > v_max_err) v_max_err = e;
                }
            }
        }
    }

    const auto traffic = w6::compute_kvq_hbm_traffic_w6(8192, 4, 128, 2);
    std::printf("[METRIC] qknorm_rope_kvq8 q_max_err=%.3e k_q8_max_err=%.3e v_q8_max_err=%.3e hbm_interm_red=%.2f%%\n",
                q_max_err, k_max_err, v_max_err, traffic.interm_reduction_ratio * 100.0);

    check(q_max_err < 1e-5, "Fused Q norm+RoPE max_abs_err < 1e-5 vs FP64");
    check(k_max_err < 0.03, "Fused K norm+RoPE+Q8_0 max_abs_err < 0.03 vs FP64");
    check(v_max_err < 0.02, "Fused V Q8_0 max_abs_err < 0.02 vs FP64");
    check(std::fabs(traffic.interm_reduction_ratio - (2.0 / 3.0)) < 1e-9,
          "Intermediate KV HBM reduction == 66.67%");
}

}  // namespace

int main() {
    test_contracts_and_env();
    test_wmma_pingpong_parity();
    test_gdn_chunk64_parity();
    test_fused_kvq8_parity();

    std::printf("SUMMARY: pass=%d fail=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
