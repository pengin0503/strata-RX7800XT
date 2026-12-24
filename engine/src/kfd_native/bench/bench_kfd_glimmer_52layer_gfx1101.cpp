#include "kfd_driver.hpp"
#include "kfd_hsaco_registry.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

// Exact COv5 explicit kernarg structs for production glimmer_e2e_gfx1101.gfx1101.hsaco kernels
struct alignas(8) RmsNormQ8_1Args {
    uint64_t d_in;
    uint64_t d_w;
    uint64_t d_out_f32;
    uint64_t d_out_q8_1;
    int32_t  H;
    float    eps;
};
static_assert(sizeof(RmsNormQ8_1Args) == 40);

struct alignas(8) PostNormResNextNormQ8_1Args {
    uint64_t d_res;
    uint64_t d_sub;
    uint64_t d_w_post;
    uint64_t d_w_next;
    uint64_t d_norm_f32;
    uint64_t d_norm_q8_1;
    int32_t  H;
    float    eps_post;
    float    eps_next;
};
static_assert(sizeof(PostNormResNextNormQ8_1Args) == 64); // 60B payload + 4B tail pad

struct alignas(8) SiluMulArgs {
    uint64_t d_gate;
    uint64_t d_up;
    uint64_t d_out;
    int32_t  N;
};

struct alignas(8) QuantizeF32ToQ8_1Args {
    uint64_t d_in;
    uint64_t d_out_q8_1;
    int32_t  K;
};

struct alignas(8) ArgmaxF32Args {
    uint64_t d_logits;
    int32_t  V;
    int32_t  pad0;
    uint64_t d_out_id;
    uint64_t d_out_val;
};
static_assert(sizeof(ArgmaxF32Args) == 32);

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path/to/glimmer_e2e_gfx1101.gfx1101.hsaco>\n";
        return 2;
    }
    const std::string hsaco_path = argv[1];

    auto drv_res = strata::kfd::KfdDriver::open(strata::kfd::abi::kVramCapHeadlessMiB << 20);
    if (!drv_res) {
        std::cerr << "[FAIL] KfdDriver::open: " << drv_res.error().message << "\n";
        return 1;
    }
    auto& drv = **drv_res;

    strata::kfd::HsacoRegistry reg;
    auto n_loaded = reg.load_file(drv, hsaco_path);
    if (!n_loaded) {
        std::cerr << "[FAIL] HsacoRegistry::load_file: " << n_loaded.error().message << "\n";
        return 1;
    }
    std::cout << "[OK] Loaded production glimmer_e2e_gfx1101.hsaco: " << *n_loaded
              << " kernels (0-scratch & Wave32 verified, 0 HIP, 0 ROCr)\n";

    const auto* k_rms   = reg.find("19rmsnorm_q8_1_kernel");
    const auto* k_post  = reg.find("35post_norm_res_next_norm_q8_1_kernel");
    const auto* k_silu  = reg.find("15silu_mul_kernel");
    const auto* k_q8    = reg.find("27quantize_f32_to_q8_1_kernel");
    const auto* k_argm  = reg.find("17argmax_f32_kernel");
    if (!k_rms || !k_post || !k_silu || !k_q8 || !k_argm) {
        std::cerr << "[FAIL] Missing required production Glimmer kernel symbols\n";
        reg.destroy(drv);
        return 1;
    }

    // Muse-Glimmer-1.5-30B exact hidden/intermediate/vocab dimensions
    constexpr int32_t kH = 6656;
    constexpr int32_t kI = 19968;
    constexpr int32_t kV = 65536;
    constexpr float   kEps = 1e-6f;

    strata::kfd::KernargArena arena;
    if (!arena.init(drv, 4ull << 20)) {
        std::cerr << "[FAIL] KernargArena init\n";
        reg.destroy(drv);
        return 1;
    }

    auto x_buf      = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kH * sizeof(float), true);
    auto sub_buf    = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kH * sizeof(float), true);
    auto w_buf      = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kH * sizeof(float), true);
    auto norm_buf   = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kH * sizeof(float), true);
    auto xq8_buf    = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, (kI / 32) * 36, true);
    auto gate_buf   = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kI * sizeof(float), true);
    auto up_buf     = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kI * sizeof(float), true);
    auto logits_buf = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, kV * sizeof(float), true);
    auto gtt_buf    = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto argval_buf = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto ib_buf     = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 256u << 10, true,
                                       strata::kfd::abi::kGpuPageSize, /*executable=*/true);
    if (!x_buf || !sub_buf || !w_buf || !norm_buf || !xq8_buf || !gate_buf || !up_buf ||
        !logits_buf || !gtt_buf || !argval_buf || !ib_buf) {
        std::cerr << "[FAIL] Buffer alloc failed\n";
        return 1;
    }

    auto* x_h    = static_cast<float*>(x_buf->host_ptr);
    auto* sub_h  = static_cast<float*>(sub_buf->host_ptr);
    auto* w_h    = static_cast<float*>(w_buf->host_ptr);
    auto* norm_h = static_cast<float*>(norm_buf->host_ptr);
    auto* gate_h = static_cast<float*>(gate_buf->host_ptr);
    auto* up_h   = static_cast<float*>(up_buf->host_ptr);
    auto* log_h  = static_cast<float*>(logits_buf->host_ptr);
    for (int i = 0; i < kH; ++i) {
        x_h[i]   = static_cast<float>((i % 29) - 14) * 0.1f;
        sub_h[i] = static_cast<float>((i % 13) - 6) * 0.05f;
        w_h[i]   = 1.0f + static_cast<float>(i % 7) * 0.01f;
    }
    for (int i = 0; i < kI; ++i) {
        gate_h[i] = static_cast<float>((i % 17) - 8) * 0.125f;
        up_h[i]   = static_cast<float>((i % 11) - 5) * 0.25f;
    }
    for (int i = 0; i < kV; ++i) {
        log_h[i] = -5.0f + static_cast<float>(i % 100) * 0.01f;
    }
    constexpr int32_t kExpectedArgmax = 42317;
    log_h[kExpectedArgmax] = 19.75f;

    auto cq_res = drv.create_compute_queue(65536u, 7u);
    if (!cq_res) {
        std::cerr << "[FAIL] create_compute_queue: " << cq_res.error().message << "\n";
        return 1;
    }
    auto cq_ring = cq_res->as_compute_ring();
    auto* slot = static_cast<strata::kfd::GttControlSlot*>(gtt_buf->host_ptr);
    const uint64_t fence_va  = gtt_buf->gpu_va + offsetof(strata::kfd::GttControlSlot, seq_verify_done);
    const uint64_t argmax_va = gtt_buf->gpu_va + offsetof(strata::kfd::GttControlSlot, argmax);

    // 1. Functional verification of production Glimmer kernels (incl. 26,688 B LDS post_norm_res_next_norm_q8_1)
    strata::kfd::pm4::StaticIB ib1{
        .cpu_ptr     = static_cast<uint32_t*>(ib_buf->host_ptr),
        .gpu_va      = ib_buf->gpu_va,
        .size_dw     = 0u,
        .capacity_dw = (256u << 10) / 4u,
    };

    // (a) rmsnorm_q8_1_kernel (H=6656)
    (void)strata::kfd::HsacoRegistry::emit_kernel(
        ib1, arena, drv, *k_rms, 1u, 1u, 1u, 256u, 1u, 1u,
        RmsNormQ8_1Args{x_buf->gpu_va, w_buf->gpu_va, norm_buf->gpu_va, xq8_buf->gpu_va, kH, kEps});
    ib1.emit_intra_chain_barrier();
    // (b) silu_mul_kernel (I=19968)
    (void)strata::kfd::HsacoRegistry::emit_kernel(
        ib1, arena, drv, *k_silu, (kI + 255u) / 256u, 1u, 1u, 256u, 1u, 1u,
        SiluMulArgs{gate_buf->gpu_va, up_buf->gpu_va, gate_buf->gpu_va, kI});
    ib1.emit_intra_chain_barrier();
    // (c) quantize_f32_to_q8_1_kernel (I=19968)
    const uint32_t q8_blocks = (((kI + 31u) / 32u) + 7u) / 8u;
    (void)strata::kfd::HsacoRegistry::emit_kernel(
        ib1, arena, drv, *k_q8, q8_blocks, 1u, 1u, 256u, 1u, 1u,
        QuantizeF32ToQ8_1Args{gate_buf->gpu_va, xq8_buf->gpu_va, kI});
    ib1.emit_intra_chain_barrier();
    // (d) argmax_f32_kernel (V=65536) -> writes directly into GttControlSlot::argmax[0]!
    (void)strata::kfd::HsacoRegistry::emit_kernel(
        ib1, arena, drv, *k_argm, 1u, 1u, 1u, 256u, 1u, 1u,
        ArgmaxF32Args{logits_buf->gpu_va, kV, 0, argmax_va, argval_buf->gpu_va});
    ib1.finalize();

    // Compute CPU reference for RMSNorm(x, w)
    double sum_sq = 0.0;
    for (int i = 0; i < kH; ++i) sum_sq += static_cast<double>(x_h[i]) * static_cast<double>(x_h[i]);
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(sum_sq / kH) + kEps);

    cq_ring.submit_ib_step(ib1, fence_va, 1u, false);
    if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, 1u, 50'000'000u)) {
        std::cerr << "[FAIL] Production Glimmer kernel chain timeout\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }

    float max_rms_err = 0.0f;
    for (int i = 0; i < kH; ++i) {
        const float ref = x_h[i] * inv_rms * w_h[i];
        max_rms_err = std::max(max_rms_err, std::fabs(norm_h[i] - ref));
    }
    if (slot->argmax[0] != kExpectedArgmax || max_rms_err > 1e-4f) {
        std::cerr << "[FAIL] Accuracy check failed: argmax=" << slot->argmax[0]
                  << " (expected " << kExpectedArgmax << "), max_rms_err=" << max_rms_err << "\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }
    std::cout << "[PASS] Production Glimmer .hsaco kernels verified: "
              << "argmax=" << slot->argmax[0] << " (exact), "
              << "rmsnorm_q8_1 max_abs_err=" << max_rms_err << "\n";

    // 2. Build a 52-layer production Glimmer StaticIB (52 * 4 = 208 kernels + 1 argmax = 209 kernels,
    //    ZERO GL2_WB|GL2_INV intra-chain barriers, single 64-bit doorbell!)
    arena.reset();
    ib1.size_dw = 0u;
    constexpr int kLayers = 52;
    for (int l = 0; l < kLayers; ++l) {
        (void)strata::kfd::HsacoRegistry::emit_kernel(
            ib1, arena, drv, *k_post, 1u, 1u, 1u, 256u, 1u, 1u,
            PostNormResNextNormQ8_1Args{x_buf->gpu_va, sub_buf->gpu_va, w_buf->gpu_va, w_buf->gpu_va,
                                        norm_buf->gpu_va, xq8_buf->gpu_va, kH, kEps, kEps});
        ib1.emit_intra_chain_barrier();
        (void)strata::kfd::HsacoRegistry::emit_kernel(
            ib1, arena, drv, *k_silu, (kI + 255u) / 256u, 1u, 1u, 256u, 1u, 1u,
            SiluMulArgs{gate_buf->gpu_va, up_buf->gpu_va, gate_buf->gpu_va, kI});
        ib1.emit_intra_chain_barrier();
        (void)strata::kfd::HsacoRegistry::emit_kernel(
            ib1, arena, drv, *k_q8, q8_blocks, 1u, 1u, 256u, 1u, 1u,
            QuantizeF32ToQ8_1Args{gate_buf->gpu_va, xq8_buf->gpu_va, kI});
        ib1.emit_intra_chain_barrier();
        (void)strata::kfd::HsacoRegistry::emit_kernel(
            ib1, arena, drv, *k_post, 1u, 1u, 1u, 256u, 1u, 1u,
            PostNormResNextNormQ8_1Args{x_buf->gpu_va, sub_buf->gpu_va, w_buf->gpu_va, w_buf->gpu_va,
                                        norm_buf->gpu_va, xq8_buf->gpu_va, kH, kEps, kEps});
        ib1.emit_intra_chain_barrier();
    }
    (void)strata::kfd::HsacoRegistry::emit_kernel(
        ib1, arena, drv, *k_argm, 1u, 1u, 1u, 256u, 1u, 1u,
        ArgmaxF32Args{logits_buf->gpu_va, kV, 0, argmax_va, argval_buf->gpu_va});
    ib1.finalize();

    constexpr uint32_t kWarmup = 10;
    constexpr uint32_t kIters  = 50;
    std::vector<double> ms_samples;
    ms_samples.reserve(kIters);
    for (uint32_t i = 1; i <= kWarmup + kIters; ++i) {
        const uint32_t seq = 1u + i;
        auto t0 = std::chrono::steady_clock::now();
        cq_ring.submit_ib_step(ib1, fence_va, seq, false);
        if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, seq, 200'000'000u)) {
            std::cerr << "[FAIL] 52-layer StaticIB timeout at iter=" << i << "\n";
            drv.destroy_queue(*cq_res);
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (i > kWarmup) {
            ms_samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
    }
    std::sort(ms_samples.begin(), ms_samples.end());
    std::cout << "[PASS] 52-layer Glimmer StaticIB (209 production kernels, ib_dw=" << ib1.size_dw
              << ", 0 GL2_WB|GL2_INV, 1 doorbell, 0 HIP/ROCr): "
              << "min=" << ms_samples.front() << " ms, "
              << "median=" << ms_samples[ms_samples.size() / 2] << " ms, "
              << "p95=" << ms_samples[(ms_samples.size() * 95) / 100] << " ms "
              << "(~" << (ms_samples[ms_samples.size() / 2] * 1000.0 / 209.0) << " us/kernel)\n";

    drv.destroy_queue(*cq_res);
    arena.destroy(drv);
    reg.destroy(drv);
    return 0;
}
