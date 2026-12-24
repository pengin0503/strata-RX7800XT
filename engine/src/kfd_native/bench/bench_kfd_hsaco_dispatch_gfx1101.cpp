#include "hsaco_elf_loader.hpp"
#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct alignas(8) AxpyKernargs {
    uint64_t x_ptr;
    uint64_t y_ptr;
    uint64_t out_ptr;
    float    alpha;
    int32_t  n;
};
static_assert(sizeof(AxpyKernargs) == 32);

std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    if (sz <= 0) return {};
    std::vector<uint8_t> out(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    ifs.read(reinterpret_cast<char*>(out.data()), sz);
    return out;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path/to/kfd_smoke_kernel_gfx1101.hsaco> [symbol.kd]\n";
        return 2;
    }
    const std::string hsaco_path = argv[1];
    const std::string target_sym = (argc >= 3) ? argv[2] : "strata_kfd_axpy_f32_gfx1101.kd";

    auto elf_bytes = read_file_bytes(hsaco_path);
    if (elf_bytes.empty()) {
        std::cerr << "[FAIL] Could not read .hsaco: " << hsaco_path << "\n";
        return 1;
    }

    auto drv_res = strata::kfd::KfdDriver::open(strata::kfd::abi::kVramCapHeadlessMiB << 20);
    if (!drv_res) {
        std::cerr << "[FAIL] KfdDriver::open: " << drv_res.error().message
                  << " (errno=" << drv_res.error().sys_errno << ")\n";
        return 1;
    }
    auto& drv = **drv_res;

    // 1. Load .hsaco PT_LOAD segments into KFD EXECUTABLE memory (256B aligned + 384B tail)
    strata::kfd::KfdBuffer code_buf{};
    auto loaded_res = strata::kfd::elf::load_hsaco_pt_load(
        elf_bytes,
        [&](uint64_t sz, uint64_t align) -> std::pair<uint64_t, uint8_t*> {
            auto b = drv.alloc_buffer(strata::kfd::MemoryDomain::ExecutableHsaco, sz, true, align, true);
            if (!b) return {0ull, nullptr};
            code_buf = *b;
            return {code_buf.gpu_va, static_cast<uint8_t*>(code_buf.host_ptr)};
        });
    if (!loaded_res) {
        std::cerr << "[FAIL] load_hsaco_pt_load: " << loaded_res.error().message << "\n";
        return 1;
    }

    // 2. Apply ELF relocations & resolve kernel descriptors (with 0-scratch & 64 KiB LDS gate)
    auto kernels_res = strata::kfd::elf::resolve_hsaco_kernels(
        elf_bytes, *loaded_res, drv.topology().requires_rsrc1_priv_workaround());
    if (!kernels_res) {
        std::cerr << "[FAIL] resolve_hsaco_kernels: " << kernels_res.error().message << "\n";
        drv.free_buffer(code_buf);
        return 1;
    }

    const strata::kfd::elf::ResolvedKernel* rk = nullptr;
    for (const auto& k : *kernels_res) {
        if (k.symbol == target_sym) {
            rk = &k;
            break;
        }
    }
    if (!rk) {
        std::cerr << "[FAIL] Kernel symbol not found: " << target_sym
                  << " (found " << kernels_res->size() << " kernels)\n";
        drv.free_buffer(code_buf);
        return 1;
    }

    std::cout << "[OK] Loaded .hsaco kernel " << rk->symbol
              << " entry_va=0x" << std::hex << rk->entry_va
              << " rsrc1=0x" << rk->rsrc1
              << " rsrc2=0x" << rk->rsrc2
              << " rsrc3=0x" << rk->rsrc3
              << " props=0x" << rk->kernel_code_properties
              << " preload=0x" << rk->kernarg_preload
              << std::dec << " kernarg_sz=" << rk->kernarg_size
              << " lds=" << rk->group_segment_fixed_size
              << " scratch=" << rk->private_segment_fixed_size
              << " wave32=" << (rk->wave32 ? 1 : 0) << "\n";

    // 3. Allocate coherent GTT test vectors (N=4096 floats), kernarg+implicitargs, control slot, StaticIB
    constexpr int32_t kN = 4096;
    constexpr uint32_t kBlockX = 256u;
    constexpr uint32_t kGridX  = static_cast<uint32_t>((kN + static_cast<int32_t>(kBlockX) - 1) / static_cast<int32_t>(kBlockX));
    constexpr float kAlpha = 2.5f;

    auto x_buf    = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto y_buf    = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto out_buf  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto karg_buf = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto gtt_buf  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto ib_buf   = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true,
                                     strata::kfd::abi::kGpuPageSize, /*executable=*/true);
    if (!x_buf || !y_buf || !out_buf || !karg_buf || !gtt_buf || !ib_buf) {
        std::cerr << "[FAIL] Buffer allocation failed\n";
        drv.free_buffer(code_buf);
        return 1;
    }

    auto* x_h   = static_cast<float*>(x_buf->host_ptr);
    auto* y_h   = static_cast<float*>(y_buf->host_ptr);
    auto* out_h = static_cast<float*>(out_buf->host_ptr);
    for (int32_t i = 0; i < kN; ++i) {
        x_h[i]   = static_cast<float>((i % 37) - 18) * 0.25f;
        y_h[i]   = static_cast<float>((i % 19) - 9) * 0.5f;
        out_h[i] = -999.0f;
    }

    // Pack explicit kernargs + COv5 256-byte implicit args immediately following
    auto* karg_bytes = static_cast<uint8_t*>(karg_buf->host_ptr);
    std::memset(karg_bytes, 0, 4096);
    AxpyKernargs ka{
        .x_ptr   = x_buf->gpu_va,
        .y_ptr   = y_buf->gpu_va,
        .out_ptr = out_buf->gpu_va,
        .alpha   = kAlpha,
        .n       = kN,
    };
    std::memcpy(karg_bytes, &ka, sizeof(ka));

    strata::kfd::elf::Cov5ImplicitArgs imp{};
    imp.block_count_x = kGridX;
    imp.block_count_y = 1u;
    imp.block_count_z = 1u;
    imp.group_size_x  = static_cast<uint16_t>(kBlockX);
    imp.group_size_y  = 1u;
    imp.group_size_z  = 1u;
    imp.grid_dims     = 1u;
    imp.private_base  = static_cast<uint32_t>(drv.apertures().scratch_base >> 32);
    imp.shared_base   = static_cast<uint32_t>(drv.apertures().lds_base >> 32);
    std::memcpy(karg_bytes + sizeof(ka), &imp, sizeof(imp));

    // Build USER_DATA SGPRs matching AMDHSA COv5 kernel_code_properties + kernarg_preload
    std::vector<uint32_t> user_sgprs;
    // bit 3 = ENABLE_SGPR_KERNARG_SEGMENT_PTR
    if (rk->kernel_code_properties & (1u << 3)) {
        user_sgprs.push_back(static_cast<uint32_t>(karg_buf->gpu_va));
        user_sgprs.push_back(static_cast<uint32_t>(karg_buf->gpu_va >> 32));
    }
    const uint32_t preload_len = rk->kernarg_preload & 0x1Fu;
    const uint32_t preload_off = (rk->kernarg_preload >> 5) & 0x1Fu;
    if (preload_len > 0u) {
        const auto* karg_u32 = reinterpret_cast<const uint32_t*>(karg_bytes);
        for (uint32_t i = 0; i < preload_len; ++i) {
            user_sgprs.push_back(karg_u32[preload_off + i]);
        }
    }

    auto cq_res = drv.create_compute_queue(65536u, 7u);
    if (!cq_res) {
        std::cerr << "[FAIL] create_compute_queue: " << cq_res.error().message << "\n";
        return 1;
    }
    auto cq_ring = cq_res->as_compute_ring();
    auto* slot = static_cast<strata::kfd::GttControlSlot*>(gtt_buf->host_ptr);
    const uint64_t fence_va = gtt_buf->gpu_va + offsetof(strata::kfd::GttControlSlot, seq_verify_done);

    strata::kfd::pm4::KernelDispatchDesc kd{
        .entry_va   = rk->entry_va,
        .rsrc1      = rk->rsrc1,
        .rsrc2      = rk->rsrc2,
        .rsrc3      = rk->rsrc3,
        .res_limits = 0u,
        .wave32     = rk->wave32,
    };

    strata::kfd::pm4::StaticIB ib{
        .cpu_ptr     = static_cast<uint32_t*>(ib_buf->host_ptr),
        .gpu_va      = ib_buf->gpu_va,
        .size_dw     = 0u,
        .capacity_dw = 1024u,
    };
    ib.emit_dispatch(kd, kGridX, 1u, 1u, kBlockX, 1u, 1u, user_sgprs);
    ib.finalize();

    // 4. First dispatch + bit-exact CPU reference verification
    cq_ring.submit_ib_step(ib, fence_va, 1u, /*send_irq=*/false);
    if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, 1u, 20'000'000u)) {
        std::cerr << "[FAIL] HSACO dispatch timeout (rptr=" << *cq_res->rptr
                  << " wptr=" << *cq_res->wptr << ")\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }

    uint32_t mismatches = 0;
    for (int32_t i = 0; i < kN; ++i) {
        const float expected = kAlpha * x_h[i] + y_h[i];
        uint32_t got_bits = 0, exp_bits = 0;
        std::memcpy(&got_bits, &out_h[i], 4);
        std::memcpy(&exp_bits, &expected, 4);
        if (got_bits != exp_bits) {
            if (mismatches < 5) {
                std::cerr << "[MISMATCH] i=" << i << " got=" << out_h[i]
                          << " expected=" << expected << "\n";
            }
            ++mismatches;
        }
    }
    if (mismatches != 0) {
        std::cerr << "[FAIL] Bit-exact verification failed: " << mismatches << " / " << kN << "\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }

    // 5. Measure 200-iter real kernel dispatch round-trip latency (0 HIP, 0 ROCr)
    constexpr uint32_t kWarmup = 20;
    constexpr uint32_t kIters  = 200;
    std::vector<double> us_samples;
    us_samples.reserve(kIters);
    for (uint32_t seq = 2; seq <= 1 + kWarmup + kIters; ++seq) {
        auto t0 = std::chrono::steady_clock::now();
        cq_ring.submit_ib_step(ib, fence_va, seq, /*send_irq=*/false);
        if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, seq, 20'000'000u)) {
            std::cerr << "[FAIL] Timeout during timed loop at seq=" << seq << "\n";
            drv.destroy_queue(*cq_res);
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (seq > 1 + kWarmup) {
            us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    std::sort(us_samples.begin(), us_samples.end());
    std::cout << "[PASS] Real .hsaco AXPY(N=" << kN << ") bit-exact verified (0/" << kN
              << " mismatches, 0 HIP, 0 ROCr) | 1-kernel dispatch+sync (" << us_samples.size() << " iters): "
              << "min=" << us_samples.front() << " us, "
              << "median=" << us_samples[us_samples.size() / 2] << " us, "
              << "p95=" << us_samples[(us_samples.size() * 95) / 100] << " us\n";

    // 6. 4-chain data-dependent dispatch inside a SINGLE StaticIB with ZERO GL2_WB|GL2_INV barriers:
    //    stage 0: b0 = alpha * x + y
    //    stage 1: b1 = alpha * b0 + y
    //    stage 2: b2 = alpha * b1 + y
    //    stage 3: out = alpha * b2 + y
    auto tmp0_buf  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto tmp1_buf  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto tmp2_buf  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, kN * sizeof(float), true);
    auto karg4_buf = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto ib4_buf   = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true,
                                      strata::kfd::abi::kGpuPageSize, /*executable=*/true);
    if (!tmp0_buf || !tmp1_buf || !tmp2_buf || !karg4_buf || !ib4_buf) {
        std::cerr << "[FAIL] 4-chain buffer alloc failed\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }
    const uint64_t chain_in[4]  = {x_buf->gpu_va, tmp0_buf->gpu_va, tmp1_buf->gpu_va, tmp2_buf->gpu_va};
    const uint64_t chain_out[4] = {tmp0_buf->gpu_va, tmp1_buf->gpu_va, tmp2_buf->gpu_va, out_buf->gpu_va};
    auto* karg4_bytes = static_cast<uint8_t*>(karg4_buf->host_ptr);
    std::memset(karg4_bytes, 0, 4096);

    strata::kfd::pm4::StaticIB ib4{
        .cpu_ptr     = static_cast<uint32_t*>(ib4_buf->host_ptr),
        .gpu_va      = ib4_buf->gpu_va,
        .size_dw     = 0u,
        .capacity_dw = 1024u,
    };
    for (int s = 0; s < 4; ++s) {
        const uint64_t off = static_cast<uint64_t>(s) * 512ull;
        AxpyKernargs ska{
            .x_ptr   = chain_in[s],
            .y_ptr   = y_buf->gpu_va,
            .out_ptr = chain_out[s],
            .alpha   = kAlpha,
            .n       = kN,
        };
        std::memcpy(karg4_bytes + off, &ska, sizeof(ska));
        std::memcpy(karg4_bytes + off + sizeof(ska), &imp, sizeof(imp));
        const uint64_t ska_va = karg4_buf->gpu_va + off;
        std::vector<uint32_t> sgprs_s;
        if (rk->kernel_code_properties & (1u << 3)) {
            sgprs_s.push_back(static_cast<uint32_t>(ska_va));
            sgprs_s.push_back(static_cast<uint32_t>(ska_va >> 32));
        }
        if (preload_len > 0u) {
            const auto* ku32 = reinterpret_cast<const uint32_t*>(karg4_bytes + off);
            for (uint32_t i = 0; i < preload_len; ++i) sgprs_s.push_back(ku32[preload_off + i]);
        }
        ib4.emit_dispatch(kd, kGridX, 1u, 1u, kBlockX, 1u, 1u, sgprs_s);
        if (s < 3) ib4.emit_intra_chain_barrier();
    }
    ib4.finalize();

    const uint32_t seq_base = 2u + kWarmup + kIters;
    cq_ring.submit_ib_step(ib4, fence_va, seq_base, /*send_irq=*/false);
    if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, seq_base, 20'000'000u)) {
        std::cerr << "[FAIL] 4-chain HSACO timeout\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }
    uint32_t mm4 = 0;
    for (int32_t i = 0; i < kN; ++i) {
        float v = x_h[i];
        for (int s = 0; s < 4; ++s) v = kAlpha * v + y_h[i];
        uint32_t gb = 0, eb = 0;
        std::memcpy(&gb, &out_h[i], 4);
        std::memcpy(&eb, &v, 4);
        if (gb != eb) ++mm4;
    }
    if (mm4 != 0) {
        std::cerr << "[FAIL] 4-chain bit-exact mismatch: " << mm4 << " / " << kN << "\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }

    std::vector<double> us4;
    us4.reserve(kIters);
    for (uint32_t i = 1; i <= kWarmup + kIters; ++i) {
        const uint32_t seq = seq_base + i;
        auto t0 = std::chrono::steady_clock::now();
        cq_ring.submit_ib_step(ib4, fence_va, seq, /*send_irq=*/false);
        if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, seq, 20'000'000u)) {
            std::cerr << "[FAIL] 4-chain timed timeout\n";
            drv.destroy_queue(*cq_res);
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (i > kWarmup) us4.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    std::sort(us4.begin(), us4.end());
    std::cout << "[PASS] Real .hsaco 4-chain L2-resident (0 GL2_WB|GL2_INV) bit-exact (0/" << kN
              << ") | 4-chain dispatch+sync (" << us4.size() << " iters): "
              << "min=" << us4.front() << " us, "
              << "median=" << us4[us4.size() / 2] << " us, "
              << "p95=" << us4[(us4.size() * 95) / 100] << " us\n";

    drv.destroy_queue(*cq_res);
    drv.free_buffer(*ib4_buf);
    drv.free_buffer(*karg4_buf);
    drv.free_buffer(*tmp2_buf);
    drv.free_buffer(*tmp1_buf);
    drv.free_buffer(*tmp0_buf);
    drv.free_buffer(*ib_buf);
    drv.free_buffer(*gtt_buf);
    drv.free_buffer(*karg_buf);
    drv.free_buffer(*out_buf);
    drv.free_buffer(*y_buf);
    drv.free_buffer(*x_buf);
    drv.free_buffer(code_buf);
    return 0;
}
