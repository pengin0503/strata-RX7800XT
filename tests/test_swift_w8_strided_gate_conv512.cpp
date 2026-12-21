// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w8_strided_gate_conv512.cpp
// Unit tests for Track 7 (Wave 8 / Session 11 Part 22):
//   swift_w8_strided_gate_conv512_gfx1101.hpp

#include "../engine/src/kernels/hip/swift_w8_strided_gate_conv512_gfx1101.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace w8 = strata::kernels::swift_w8_strided_gate_conv512;

static int g_passed = 0;
static int g_failed = 0;
static float g_max_gate_err = 0.0f;
static float g_max_conv_ple_err = 0.0f;
static float g_max_conv_240_err = 0.0f;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static void test_budgets_and_contract() {
    // Compile-time validator checks
    static_assert(w8::Contract256x2::kOk, "Contract (256, 2, 64, 0) must pass");
    static_assert(w8::Contract512x1::kOk, "Contract (512, 1, 64, 0) must pass");
    static_assert(w8::Contract256x2::kActiveWavesPerCu == 16, "256x2 => 16 waves/CU");
    static_assert(w8::Contract512x1::kActiveWavesPerCu == 16, "512x1 => 16 waves/CU");

    check(w8::kWaveSize == 32, "budget: Wave32");
    check(w8::kGfx1101Cus == 60, "budget: 60 CUs");
    check(w8::kLdsBytes == 0u, "budget: 0 B LDS");
    check(w8::kScratchBytes == 0u, "budget: 0 B scratch");
    check(w8::kMaxVgpr == 64, "budget: VGPR <= 64");
    check(w8::kConv512PackSize == 512, "budget: Conv512 pack = 512");

    check(w8::RDNA3NormLaunchBoundsContract::is_valid(256, 2, 64, 0u),
          "contract: (256, 2, 64, 0B) valid");
    check(w8::RDNA3NormLaunchBoundsContract::is_valid(512, 1, 48, 0u),
          "contract: (512, 1, 48, 0B) valid");
    check(!w8::RDNA3NormLaunchBoundsContract::is_valid(256, 2, 65, 0u),
          "contract: rejects VGPR=65");
    check(!w8::RDNA3NormLaunchBoundsContract::is_valid(256, 2, 64, 4u),
          "contract: rejects SCR=4B");
    check(!w8::RDNA3NormLaunchBoundsContract::is_valid(256, 1, 64, 0u),
          "contract: rejects (256, 1)");
    check(!w8::RDNA3NormLaunchBoundsContract::is_valid(128, 4, 64, 0u),
          "contract: rejects (128, 4)");
}

static void test_env_switch() {
    unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
    check(w8::env_enabled() == true, "env: unset defaults ON");

    setenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", "", 1);
    check(w8::env_enabled() == true, "env: empty defaults ON");

    setenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", "1", 1);
    check(w8::env_enabled() == true, "env: '1' enables");

    setenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", "0", 1);
    check(w8::env_enabled() == false, "env: '0' disables (kill-switch)");

    unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
}

static void ref_cont_plus_gate(
    const float* attn_in,
    const w8::StridedGateView& av,
    const float* gate_in,
    const w8::StridedGateView& gv,
    float* out,
    w8::GateKind kind) {
    const std::size_t n =
        static_cast<std::size_t>(av.rows) *
        static_cast<std::size_t>(av.heads) *
        static_cast<std::size_t>(av.head_dim);
    std::vector<float> attn_cont(n, 0.0f);
    std::vector<float> gate_cont(n, 0.0f);

    for (int r = 0; r < av.rows; ++r) {
        for (int h = 0; h < av.heads; ++h) {
            for (int d = 0; d < av.head_dim; ++d) {
                const std::size_t ci =
                    (static_cast<std::size_t>(r) * av.heads + h) * av.head_dim + d;
                attn_cont[ci] = attn_in[r * av.row_stride + h * av.head_stride + d];
                gate_cont[ci] = gate_in[r * gv.row_stride + h * gv.head_stride + d];
            }
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        const float sig = 1.0f / (1.0f + std::exp(-gate_cont[i]));
        const float g = (kind == w8::GateKind::SiLU) ? (gate_cont[i] * sig) : sig;
        out[i] = attn_cont[i] * g;
    }
}

static void test_strided_attn_gate() {
    std::mt19937 rng(0x78005808u);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    // Non-contiguous padded strided attention view:
    //   rows=12, heads=8, head_dim=129 (odd tail tests scalar + VOPD pair loop)
    //   attn_head_stride=160, attn_row_stride=1400 (interleaved + padded gaps)
    const int rows = 12;
    const int heads = 8;
    const int head_dim = 129;
    w8::StridedGateView av{rows, heads, head_dim, 1400, 160};
    w8::StridedGateView gv{rows, heads, head_dim, 1360, 144};

    std::vector<float> attn_buf(static_cast<std::size_t>(rows) * av.row_stride, -999.0f);
    std::vector<float> gate_buf(static_cast<std::size_t>(rows) * gv.row_stride, 777.0f);

    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < heads; ++h) {
            for (int d = 0; d < head_dim; ++d) {
                attn_buf[static_cast<std::size_t>(r * av.row_stride + h * av.head_stride + d)] = dist(rng);
                gate_buf[static_cast<std::size_t>(r * gv.row_stride + h * gv.head_stride + d)] = dist(rng);
            }
        }
    }

    const std::size_t n = static_cast<std::size_t>(rows) * heads * head_dim;
    const std::ptrdiff_t out_head_stride = head_dim;
    const std::ptrdiff_t out_row_stride = heads * head_dim;

    for (w8::GateKind kind : {w8::GateKind::Sigmoid, w8::GateKind::SiLU}) {
        std::vector<float> ref(n, 0.0f);
        std::vector<float> got(n, 0.0f);
        ref_cont_plus_gate(attn_buf.data(), av, gate_buf.data(), gv, ref.data(), kind);

        unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
        const w8::StridedGateStats stats_on = w8::swift_strided_attn_gate_w8(
            attn_buf.data(), av, gate_buf.data(), gv,
            got.data(), out_row_stride, out_head_stride, kind);

        float max_err = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
        }
        g_max_gate_err = std::max(g_max_gate_err, max_err);

        check(stats_on.used_strided_fast_path,
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: fast path ON" : "gate_silu: fast path ON");
        check(stats_on.cont_copy_bytes == 0u,
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: 0 B cont copy" : "gate_silu: 0 B cont copy");
        check(stats_on.saved_cont_copy_bytes == n * sizeof(float),
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: saved full cont bytes" : "gate_silu: saved full cont bytes");
        check(max_err <= 1e-6f,
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: max_abs_err <= 1e-6" : "gate_silu: max_abs_err <= 1e-6");

        // Kill-switch check
        setenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", "0", 1);
        std::vector<float> got_off(n, 0.0f);
        const w8::StridedGateStats stats_off = w8::swift_strided_attn_gate_w8(
            attn_buf.data(), av, gate_buf.data(), gv,
            got_off.data(), out_row_stride, out_head_stride, kind);
        float max_err_off = 0.0f;
        for (std::size_t i = 0; i < n; ++i) {
            max_err_off = std::max(max_err_off, std::fabs(got_off[i] - ref[i]));
        }
        check(!stats_off.used_strided_fast_path && stats_off.cont_copy_bytes == n * sizeof(float),
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: kill-switch disables fast path" : "gate_silu: kill-switch disables fast path");
        check(max_err_off <= 1e-6f,
              kind == w8::GateKind::Sigmoid ? "gate_sigmoid: kill-switch parity <= 1e-6" : "gate_silu: kill-switch parity <= 1e-6");
        unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
    }
}

static void ref_scalar_im2col_conv(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    const w8::Conv512Params& p) {
    const int oh_max = p.oh();
    const int ow_max = p.ow();
    const int k_hw = p.kh * p.kw;
    const int ic_kh_kw = p.ic * k_hw;

    // Explicit im2col buffer per spatial position for ground-truth reference
    std::vector<float> col(static_cast<std::size_t>(ic_kh_kw), 0.0f);

    for (int oc = 0; oc < p.oc; ++oc) {
        const float* w_oc = weight + static_cast<std::ptrdiff_t>(oc) * ic_kh_kw;
        for (int oh = 0; oh < oh_max; ++oh) {
            for (int ow = 0; ow < ow_max; ++ow) {
                int cidx = 0;
                for (int ic = 0; ic < p.ic; ++ic) {
                    for (int kh = 0; kh < p.kh; ++kh) {
                        for (int kw = 0; kw < p.kw; ++kw) {
                            const int ih = oh * p.stride_h - p.pad_h + kh * p.dilation_h;
                            const int iw = ow * p.stride_w - p.pad_w + kw * p.dilation_w;
                            if (ih >= 0 && ih < p.ih && iw >= 0 && iw < p.iw) {
                                col[static_cast<std::size_t>(cidx)] =
                                    input[(static_cast<std::size_t>(ic) * p.ih + ih) * p.iw + iw];
                            } else {
                                col[static_cast<std::size_t>(cidx)] = 0.0f;
                            }
                            ++cidx;
                        }
                    }
                }
                float acc = bias ? bias[oc] : 0.0f;
                for (int k = 0; k < ic_kh_kw; ++k) {
                    acc = std::fmaf(col[static_cast<std::size_t>(k)], w_oc[k], acc);
                }
                output[(static_cast<std::size_t>(oc) * oh_max + oh) * ow_max + ow] = acc;
            }
        }
    }
}

static void run_conv_case(
    const w8::Conv512Params& p,
    uint32_t seed,
    const char* label,
    bool expect_128x_vs_4,
    float* out_max_err) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const std::size_t in_n = static_cast<std::size_t>(p.ic) * p.ih * p.iw;
    const std::size_t w_n = static_cast<std::size_t>(p.oc) * p.ic * p.kh * p.kw;
    const int oh = p.oh();
    const int ow = p.ow();
    const std::size_t out_n = static_cast<std::size_t>(p.oc) * oh * ow;

    std::vector<float> input(in_n);
    std::vector<float> weight(w_n);
    std::vector<float> bias(static_cast<std::size_t>(p.oc));
    for (auto& v : input) v = dist(rng);
    for (auto& v : weight) v = dist(rng);
    for (auto& v : bias) v = dist(rng);

    std::vector<float> ref(out_n, 0.0f);
    std::vector<float> got(out_n, 0.0f);
    ref_scalar_im2col_conv(input.data(), weight.data(), bias.data(), ref.data(), p);

    unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
    const w8::Conv512Plan plan =
        w8::swift_small_im2col_conv512_w8(input.data(), weight.data(), bias.data(), got.data(), p);

    float max_err = 0.0f;
    for (std::size_t i = 0; i < out_n; ++i) {
        max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    }
    *out_max_err = std::max(*out_max_err, max_err);

    char msg[128];
    std::snprintf(msg, sizeof(msg), "%s: use_conv512 active", label);
    check(plan.use_conv512, msg);

    std::snprintf(msg, sizeof(msg), "%s: max_abs_err <= 1e-6", label);
    check(max_err <= 1e-6f, msg);

    if (expect_128x_vs_4) {
        std::snprintf(msg, sizeof(msg), "%s: WG reduction == 128x vs 4-elem baseline", label);
        check(std::fabs(plan.wg_reduction_vs_4 - 128.0) < 1e-9, msg);
    }

    // Kill-switch verification
    setenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512", "0", 1);
    std::vector<float> got_off(out_n, 0.0f);
    const w8::Conv512Plan plan_off =
        w8::swift_small_im2col_conv512_w8(input.data(), weight.data(), bias.data(), got_off.data(), p);
    float max_err_off = 0.0f;
    for (std::size_t i = 0; i < out_n; ++i) {
        max_err_off = std::max(max_err_off, std::fabs(got_off[i] - ref[i]));
    }
    std::snprintf(msg, sizeof(msg), "%s: kill-switch disables conv512 & keeps parity", label);
    check(!plan_off.use_conv512 && max_err_off <= 1e-6f, msg);
    unsetenv("STRATA_SWIFT_W8_STRIDED_GATE_CONV512");
}

static void test_conv512_shapes() {
    // PLE shape: IC*KH*KW = 4, spatial = 32*32 = 1024 (exact multiple of 512 => 128x WG reduction vs 4-elem baseline)
    w8::Conv512Params ple{};
    ple.ic = 1;
    ple.ih = 33;
    ple.iw = 33;
    ple.oc = 4;
    ple.kh = 2;
    ple.kw = 2;
    ple.stride_h = 1;
    ple.stride_w = 1;
    ple.pad_h = 0;
    ple.pad_w = 0;
    check(ple.ic_kh_kw() == 4, "conv512: PLE ic_kh_kw == 4");
    run_conv_case(ple, 0x1004u, "conv512_ple_4", true, &g_max_conv_ple_err);

    // K=3, IC=80 => IC*KH*KW = 240 (< 512), spatial = 1*512 = 512 (128x WG reduction vs 4-elem baseline)
    w8::Conv512Params c240{};
    c240.ic = 80;
    c240.ih = 1;
    c240.iw = 512;
    c240.oc = 4;
    c240.kh = 1;
    c240.kw = 3;
    c240.stride_h = 1;
    c240.stride_w = 1;
    c240.pad_h = 0;
    c240.pad_w = 1;
    check(c240.ic_kh_kw() == 240, "conv512: K=3,IC=80 ic_kh_kw == 240");
    run_conv_case(c240, 0x2400u, "conv512_ic80_k3_240", true, &g_max_conv_240_err);

    // Non-multiple-of-512 tail shape check (ic_kh_kw = 4, spatial = 19*29 = 551)
    w8::Conv512Params tail{};
    tail.ic = 4;
    tail.ih = 19;
    tail.iw = 29;
    tail.oc = 2;
    tail.kh = 1;
    tail.kw = 1;
    run_conv_case(tail, 0x5510u, "conv512_tail_551", false, &g_max_conv_ple_err);

    // Large channel (ic_kh_kw == 512) must bypass conv512 automatically
    w8::Conv512Params big{};
    big.ic = 512;
    big.ih = 4;
    big.iw = 4;
    big.oc = 1;
    big.kh = 1;
    big.kw = 1;
    const w8::Conv512Plan big_plan = w8::make_conv512_plan(big, true);
    check(!big_plan.use_conv512, "conv512: ic_kh_kw == 512 bypasses conv512");
}

int main() {
    test_budgets_and_contract();
    test_env_switch();
    test_strided_attn_gate();
    test_conv512_shapes();

    std::printf(
        "test_swift_w8_strided_gate_conv512: %d passed, %d failed "
        "(max_gate_err=%.3e, max_conv_ple_err=%.3e, max_conv_240_err=%.3e)\n",
        g_passed, g_failed,
        static_cast<double>(g_max_gate_err),
        static_cast<double>(g_max_conv_ple_err),
        static_cast<double>(g_max_conv_240_err));

    return (g_failed == 0) ? 0 : 1;
}
