// Track 6 test: Prefill W3/W4 unified wiring + CPU PLE AVX2 prefetch gather bridge.
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. tests/test_prefill_w3w4_cpu_ple_wiring.cpp -o /tmp/test_t6 && /tmp/test_t6
//   (also test with -mavx2 -mfma if supported by host CPU)

#include "engine/src/prefill/swift_prefill_w3w4_unified_wiring_gfx1101.hpp"
#include "engine/src/prefill/swift_w7_prefill_callsite_bridge_gfx1101.hpp"
#include "engine/src/kernels/cpu/ple_avx2_wired_bridge.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

bool approx_eq(float a, float b, float tol = 1e-4f) {
    return std::fabs(a - b) <= tol * (1.0f + std::max(std::fabs(a), std::fabs(b)));
}

void test_prefill_w3w4_defaults_and_gates() {
    namespace w = strata::prefill::w3w4_wiring;

    static_assert(w::kW3W4ArmCount == 3u, "Expected 3 W3/W4 arms");
    static_assert(w::kW3W4AllMask == 0x7u, "Expected 3-bit mask 0x7");

    ::unsetenv("STRATA_PF_PFG_W3");
    ::unsetenv("STRATA_SWIFT_LONGCTX_W4");
    ::unsetenv("STRATA_PF_GDN_KVQ_W4");

    const uint32_t mask0 = w::w3w4_active_mask_uncached();
    assert(mask0 == 0u);
    assert(w::w3w4_active_count(mask0) == 0u);

    const std::string summary = w::w3w4_summary();
    std::printf("%s\n", summary.c_str());
    assert(summary.find("prefill_w3w4: active=0/3 mask=0x0") != std::string::npos);

    ::setenv("STRATA_PF_PFG_W3", "1", 1);
    ::setenv("STRATA_SWIFT_LONGCTX_W4", "1", 1);
    ::setenv("STRATA_PF_GDN_KVQ_W4", "1", 1);
    const uint32_t mask1 = w::w3w4_active_mask_uncached();
    assert(mask1 == w::kW3W4AllMask);
    assert(w::w3w4_active_count(mask1) == 3u);

    ::unsetenv("STRATA_PF_PFG_W3");
    ::unsetenv("STRATA_SWIFT_LONGCTX_W4");
    ::unsetenv("STRATA_PF_GDN_KVQ_W4");
}

void test_pfg_w3_wiring() {
    namespace w = strata::prefill::w3w4_wiring;
    namespace pfg = strata::prefill::pfg_w3;

    // Verify XOR swizzle bijection and self-inverse property across 8 rows x 64 cols.
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < pfg::kW3Bk; ++c) {
            const int sc = pfg::pfg_lds_xor_swizzle_col(r, c);
            assert(sc >= 0 && sc < pfg::kW3Bk);
            assert(pfg::pfg_lds_xor_swizzle_col(r, sc) == c);
        }
    }

    // Fused shared-expert sigmoid epilogue (disabled vs enabled).
    const float shared_in[4] = {1.0f, -2.0f, 3.5f, 0.25f};
    const float sg[2] = {0.0f, 2.0f};
    float out[4] = {};
    assert(!w::dispatch_shared_epilogue_sigmoid_w3(shared_in, sg, out, 2, 2, 2, 2, false));
    assert(w::dispatch_shared_epilogue_sigmoid_w3(shared_in, sg, out, 2, 2, 2, 2, true));
    assert(approx_eq(out[0], 0.5f));
    assert(approx_eq(out[1], -1.0f));
    const float g1 = 1.0f / (1.0f + std::exp(-2.0f));
    assert(approx_eq(out[2], 3.5f * g1));
    assert(approx_eq(out[3], 0.25f * g1));

    // HC-down + SiLU reference tile.
    constexpr int M = 2, K = 4, ND = 2, NI = 1;
    uint16_t X[M * K];
    uint16_t Wd[ND * K];
    uint16_t Wi[NI * K];
    for (int i = 0; i < M * K; ++i) X[i] = pfg::pfg_w3_f32_to_bf16_rn(0.5f);
    for (int i = 0; i < ND * K; ++i) Wd[i] = pfg::pfg_w3_f32_to_bf16_rn(1.0f);
    for (int i = 0; i < NI * K; ++i) Wi[i] = pfg::pfg_w3_f32_to_bf16_rn(2.0f);
    uint16_t lo[M * ND] = {};
    float inj[M * NI] = {};
    assert(w::dispatch_hcdown_silu_w3_ref(X, K, Wd, Wi, ND, NI, lo, inj, M, K, 1.0f, true));
    assert(approx_eq(inj[0], 4.0f));
    assert(approx_eq(pfg::pfg_w3_bf16_to_f32(lo[0]), pfg::pfg_w3_silu(2.0f), 2e-2f));
}

void test_longctx_w4_wiring() {
    namespace w = strata::prefill::w3w4_wiring;
    namespace lc = strata::prefill::swift_longctx_w4;

    lc::TrimRingConfig cfg{};
    cfg.profile = lc::VramProfile::Display;
    cfg.min_free_headroom_mib = 512;  // Must be clamped up to 1536 MiB.
    cfg.base_resident_mib = 11000;
    cfg.active_kv_mib = 3000;
    cfg.transient_peak_mib = 1000;
    cfg.kvg_page_bytes = 256 * 1024;
    const lc::TrimRingDecision d = w::dispatch_evaluate_kvg_trim_budget(cfg);
    assert(d.enforced_headroom_mib == 1536);
    assert(d.trigger_trim);
    assert(d.trim_mib == 1176);
    assert(d.swap_zero_safe);

    const std::vector<uint32_t> pages = {5, 6, 7, 7, 10, 11, 12, 20};
    const lc::CoalesceResult cr = w::dispatch_coalesce_sdma_page_spans(pages, 64u, 1u);
    assert(cr.unique_page_count == 7u);
    assert(cr.coalesced_descriptors == 3u);
    assert(cr.descriptor_reduction_ratio() > 0.5);
}

void test_gdn_kvq_w4_wiring() {
    namespace w = strata::prefill::w3w4_wiring;
    namespace gk = strata::prefill::gdn_kvq_w4;

    constexpr int N = 64;
    float g[N];
    float out_w4[N] = {};
    float out_ref[N] = {};
    for (int i = 0; i < N; ++i) {
        g[i] = -0.05f * static_cast<float>((i % 7) + 1);
    }
    assert(!w::dispatch_gdn_chunk_prefix_w4(g, out_w4, N, nullptr, false));
    assert(w::dispatch_gdn_chunk_prefix_w4(g, out_w4, N, nullptr, true));
    gk::gdn_chunk_prefix_sequential_ref(g, out_ref, N);
    for (int i = 0; i < N; ++i) {
        assert(approx_eq(out_w4[i], out_ref[i], 1e-5f));
    }

    constexpr int kTok = 2, kQH = 2, kKVH = 1, kDim = 32;
    std::vector<float> q_in(kTok * kQH * kDim, 0.25f);
    std::vector<float> k_in(kTok * kKVH * kDim, -0.5f);
    std::vector<float> v_in(kTok * kKVH * kDim, 1.0f);
    std::vector<gk::Float4> q_out(kTok * kQH * (kDim / 4));
    std::vector<gk::Q8_0Block> k_q8(kTok * kKVH * (kDim / 32));
    std::vector<gk::Q8_0Block> v_q8(kTok * kKVH * (kDim / 32));
    std::size_t vec4_stores = 0;
    assert(w::dispatch_fused_qknorm_rope_kvq8_w4(
        q_in.data(), k_in.data(), v_in.data(),
        nullptr, nullptr,
        q_out.data(), k_q8.data(), v_q8.data(),
        kTok, kQH, kKVH, kDim, 0, 1e-6f, 10000.0f,
        nullptr, &vec4_stores, true));
    assert(vec4_stores == static_cast<std::size_t>(kTok * kQH * (kDim / 4)));

    float v_deq[32] = {};
    gk::q8_0_dequantize_group32(&v_q8[0], v_deq);
    for (int i = 0; i < 32; ++i) {
        assert(approx_eq(v_deq[i], 1.0f, 0.02f));
    }
}

void test_cpu_ple_avx2_bridge() {
    namespace pb = strata::kernels::cpu::ple_bridge;
    namespace t9 = strata::kernels::cpu::track9;

    std::printf("ple_avx2_bridge: backend=%s have_avx2_fma=%d\n",
                pb::kActiveBackendName, pb::kHaveAvx2Fma ? 1 : 0);

    ::unsetenv("STRATA_PLE_AVX2_GATHER");
    assert(pb::ple_avx2_gather_enabled());
    ::setenv("STRATA_PLE_AVX2_GATHER", "0", 1);
    assert(!pb::ple_avx2_gather_enabled());
    ::unsetenv("STRATA_PLE_AVX2_GATHER");

    constexpr size_t kNumRows = 8;
    constexpr size_t kDim = 64;
    constexpr size_t kBlocksPerRow = kDim / t9::kBlockElems;
    constexpr size_t kRowBytes = kBlocksPerRow * sizeof(t9::block_q4_0_t);
    static_assert(sizeof(t9::block_q4_0_t) == 18, "block_q4_0_t size mismatch");

    // FP16 1.0 = 0x3C00
    std::vector<uint8_t> table(kNumRows * kRowBytes, 0);
    for (size_t r = 0; r < kNumRows; ++r) {
        for (size_t b = 0; b < kBlocksPerRow; ++b) {
            uint8_t* blk = table.data() + r * kRowBytes + b * 18;
            const uint16_t d = 0x3C00u;
            std::memcpy(blk, &d, sizeof(d));
            for (int j = 0; j < 16; ++j) {
                const uint8_t lo = static_cast<uint8_t>((r + b + j) & 0x0Fu);
                const uint8_t hi = static_cast<uint8_t>((r + b + j + 5) & 0x0Fu);
                blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }

    const int32_t token_ids[5] = {0, 3, 7, 2, 5};
    const float row_scales[5] = {1.0f, 0.5f, 1.5f, -0.25f, 0.75f};

    std::vector<float> out_q4_bridge(kDim, 0.0f);
    std::vector<float> out_q4_ref(kDim, 0.0f);
    pb::ple_gather_dequant_q4_0(table.data(), kRowBytes, token_ids, 5, kDim, row_scales, out_q4_bridge.data());
    t9::ple_gather_dequant_q4_0_scalar(table.data(), kRowBytes, token_ids, 5, kDim, row_scales, out_q4_ref.data());
    for (size_t i = 0; i < kDim; ++i) {
        assert(approx_eq(out_q4_bridge[i], out_q4_ref[i], 1e-5f));
    }

    std::vector<float> out_iq4_bridge(kDim, 0.0f);
    std::vector<float> out_iq4_ref(kDim, 0.0f);
    pb::ple_gather_dequant_iq4_nl(table.data(), kRowBytes, token_ids, 5, kDim, row_scales, out_iq4_bridge.data());
    t9::ple_gather_dequant_iq4_nl_scalar(table.data(), kRowBytes, token_ids, 5, kDim, row_scales, out_iq4_ref.data());
    for (size_t i = 0; i < kDim; ++i) {
        assert(approx_eq(out_iq4_bridge[i], out_iq4_ref[i], 1e-4f));
    }

    constexpr size_t kDotBlocks = 7;
    std::vector<t9::block_iq4_nl_t> x(kDotBlocks);
    std::vector<t9::block_q8_0_t> y(kDotBlocks);
    for (size_t b = 0; b < kDotBlocks; ++b) {
        x[b].d = 0x3800u;  // 0.5
        y[b].d = 0x3C00u;  // 1.0
        for (int j = 0; j < 16; ++j) {
            x[b].qs[j] = static_cast<uint8_t>(((b + j) & 0x0Fu) | (((b + j + 3) & 0x0Fu) << 4));
        }
        for (int j = 0; j < 32; ++j) {
            y[b].qs[j] = static_cast<int8_t>((static_cast<int>(j) % 13) - 6);
        }
    }
    const float dot_bridge = pb::cold_expert_dot_iq4nl_q8_0(x.data(), y.data(), kDotBlocks);
    const float dot_ref = t9::cold_expert_dot_iq4nl_q8_0_scalar(x.data(), y.data(), kDotBlocks);
    assert(approx_eq(dot_bridge, dot_ref, 1e-4f));
}

}  // namespace

int main() {
    test_prefill_w3w4_defaults_and_gates();
    test_pfg_w3_wiring();
    test_longctx_w4_wiring();
    test_gdn_kvq_w4_wiring();
    test_cpu_ple_avx2_bridge();
    std::printf("PASS: prefill W3/W4 unified wiring + CPU PLE AVX2 prefetch gather bridge\n");
    return 0;
}
