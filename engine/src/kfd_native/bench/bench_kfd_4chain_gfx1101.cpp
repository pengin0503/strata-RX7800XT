#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"
#include "sdma_v6_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    const std::string_view arg1 = (argc > 1) ? std::string_view(argv[1]) : std::string_view{};
    const bool probe_only   = (arg1 == "--probe-only");
    const bool sdma_only    = (arg1 == "--sdma-only");
    const bool bare_release = (arg1 == "--bare-release");
    const bool no_doorbell  = (arg1 == "--no-doorbell");
    auto drv_res = strata::kfd::KfdDriver::open(strata::kfd::abi::kVramCapHeadlessMiB << 20);
    if (!drv_res) {
        std::cerr << "[FAIL/SKIP] KfdDriver::open failed: "
                  << drv_res.error().message << " (errno=" << drv_res.error().sys_errno << ")\n";
        return 1;
    }
    auto& drv = **drv_res;
    const auto& topo = drv.topology();
    const auto cwsr = strata::kfd::abi::compute_gfx1101_cwsr(topo);
    std::cout << "[OK] Opened RX 7800 XT via /dev/kfd v" << drv.kfd_major() << "." << drv.kfd_minor()
              << " (gpu_id=" << topo.gpu_id
              << ", renderD" << topo.drm_render_minor
              << ", CUs=" << topo.cu_count()
              << ", waves=" << topo.wave_count()
              << ", GC=" << topo.gc.major << "." << topo.gc.minor << "." << topo.gc.revision
              << ", PRIV_WA=" << (topo.requires_rsrc1_priv_workaround() ? 1 : 0)
              << ", CWSR=" << cwsr.total_alloc_size << " B)\n"
              << "[INFO] Apertures: lds=0x" << std::hex << drv.apertures().lds_base
              << " scratch=0x" << drv.apertures().scratch_base
              << " gpuvm=[0x" << drv.apertures().gpuvm_base << ", 0x" << drv.apertures().gpuvm_limit << "]"
              << std::dec << "\n";

    if (probe_only) {
        auto gtt_test = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
        auto vram_test = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, 4096, false);
        if (!gtt_test || !vram_test) {
            std::cerr << "[FAIL] probe-only alloc failed\n";
            return 1;
        }
        std::cout << "[PASS] --probe-only: gtt_va=0x" << std::hex << gtt_test->gpu_va
                  << " vram_va=0x" << vram_test->gpu_va << std::dec << " (no queue created)\n";
        drv.free_buffer(*vram_test);
        drv.free_buffer(*gtt_test);
        return 0;
    }

    // 1. Allocate coherent GTT control slot + StaticIB buffer
    auto gtt_res = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true);
    auto ib_res  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 4096, true,
                                    strata::kfd::abi::kGpuPageSize, /*executable=*/true);
    if (!gtt_res || !ib_res) {
        std::cerr << "[FAIL] GTT alloc failed\n";
        return 1;
    }
    auto* slot = static_cast<strata::kfd::GttControlSlot*>(gtt_res->host_ptr);
    const uint64_t fence_va = gtt_res->gpu_va + offsetof(strata::kfd::GttControlSlot, seq_verify_done);

    if (sdma_only) {
        auto sq_res = drv.create_sdma_queue(65536u);
        auto vram_res = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, 1u << 20, false);
        auto dst_gtt  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 1u << 20, true);
        if (!sq_res || !vram_res || !dst_gtt) {
            std::cerr << "[FAIL] SDMA setup failed\n";
            return 1;
        }
        std::cout << "[INFO] SDMA queue_id=" << sq_res->queue_id
                  << " ring_va=0x" << std::hex << sq_res->ring_buf.gpu_va
                  << " wptr_va=0x" << sq_res->ptr_buf.gpu_va
                  << " vram_va=0x" << vram_res->gpu_va
                  << " dst_va=0x" << dst_gtt->gpu_va << std::dec << "\n";
        auto sdma_ring = sq_res->as_sdma_ring();
        uint32_t sdma_pkts[64]{};
        strata::kfd::sdma6::CommandWriter sw{sdma_pkts, 64, 0};
        constexpr uint32_t kMagic = 0xDEADBEEFu;
        constexpr uint32_t kCopyBytes = 1u << 20;
        sw.const_fill(vram_res->gpu_va, kMagic, kCopyBytes, /*fillsize=*/2u);
        sw.copy_linear(vram_res->gpu_va, dst_gtt->gpu_va, kCopyBytes);
        const uint64_t sdma_fence_va = gtt_res->gpu_va + offsetof(strata::kfd::GttControlSlot, seq_ctx_done);
        sw.fence32(sdma_fence_va, 1u);
        auto s0 = std::chrono::steady_clock::now();
        sdma_ring.submit_dwords(sdma_pkts, sw.count_dw);
        if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_ctx_done, 1u, 50'000'000u)) {
            std::cerr << "[FAIL] SDMA v6 timeout (rptr=" << *sq_res->rptr
                      << " wptr=" << *sq_res->wptr << ")\n";
            drv.destroy_queue(*sq_res);
            return 1;
        }
        auto s1 = std::chrono::steady_clock::now();
        const double sdma_us = std::chrono::duration<double, std::micro>(s1 - s0).count();
        const auto* out_u32 = static_cast<const uint32_t*>(dst_gtt->host_ptr);
        uint32_t mismatches = 0;
        for (uint32_t i = 0; i < kCopyBytes / 4u; ++i) {
            if (out_u32[i] != kMagic) ++mismatches;
        }
        std::cout << (mismatches == 0 ? "[PASS]" : "[FAIL]")
                  << " SDMA v6 1 MiB verified (mismatches=" << mismatches
                  << ", " << sdma_us << " us, rptr=" << *sq_res->rptr
                  << ", wptr=" << *sq_res->wptr << ")\n";
        drv.destroy_queue(*sq_res);
        drv.free_buffer(*dst_gtt);
        drv.free_buffer(*vram_res);
        drv.free_buffer(*ib_res);
        drv.free_buffer(*gtt_res);
        return mismatches == 0 ? 0 : 1;
    }

    // 2. Create Compute PM4 Queue & test 4-chain intra-barrier StaticIB + RELEASE_MEM round-trip
    auto cq_res = drv.create_compute_queue(65536u, 7u);
    if (!cq_res) {
        std::cerr << "[FAIL] create_compute_queue: " << cq_res.error().message
                  << " (errno=" << cq_res.error().sys_errno << ")\n";
        return 1;
    }
    std::cout << "[INFO] Compute queue_id=" << cq_res->queue_id
              << " raw_doorbell_offset=0x" << std::hex << cq_res->raw_doorbell_offset
              << " ring_va=0x" << cq_res->ring_buf.gpu_va
              << " wptr_va=0x" << cq_res->ptr_buf.gpu_va
              << " fence_va=0x" << fence_va
              << " ib_va=0x" << ib_res->gpu_va
              << std::dec << "\n";
    auto cq_ring = cq_res->as_compute_ring();

    if (no_doorbell) {
        std::cout << "[INFO] --no-doorbell: queue created, sleeping 50ms without ringing doorbell...\n";
        for (int i = 0; i < 50'000'000; ++i) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        drv.destroy_queue(*cq_res);
        drv.free_buffer(*ib_res);
        drv.free_buffer(*gtt_res);
        std::cout << "[PASS] --no-doorbell clean destroy\n";
        return 0;
    }

    if (bare_release) {
        auto push = [&](uint32_t w) noexcept {
            cq_ring.ring_dw[cq_ring.put_dw++ & cq_ring.ring_mask_dw] = w;
        };
        push(strata::kfd::pm4::pkt3(strata::kfd::pm4::OP_RELEASE_MEM, 7u, 0x00u));
        push(strata::kfd::pm4::REL_GCR_STEP_EXIT | (strata::kfd::pm4::EV_IDX_EOP << 8) |
             strata::kfd::pm4::EV_BOTTOM_OF_PIPE_TS);
        push(strata::kfd::pm4::rel_w2(strata::kfd::pm4::REL_DATA_32,
                                      strata::kfd::pm4::REL_INT_WC_NO_IRQ, 1u));
        push(static_cast<uint32_t>(fence_va) & ~3u);
        push(static_cast<uint32_t>(fence_va >> 32));
        push(1u);
        push(0u);
        push(0u);
        std::atomic_thread_fence(std::memory_order_release);
        *cq_ring.wptr_mem   = cq_ring.put_dw;
        *cq_ring.doorbell64 = cq_ring.put_dw;
        const bool ok = strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, 1u, 10'000'000u);
        std::cout << (ok ? "[PASS]" : "[FAIL]")
                  << " bare RELEASE_MEM: observed=" << slot->seq_verify_done
                  << " rptr=" << *cq_res->rptr << " wptr=" << *cq_res->wptr << "\n";
        drv.destroy_queue(*cq_res);
        drv.free_buffer(*ib_res);
        drv.free_buffer(*gtt_res);
        return ok ? 0 : 1;
    }

    strata::kfd::pm4::StaticIB ib{
        .cpu_ptr     = static_cast<uint32_t*>(ib_res->host_ptr),
        .gpu_va      = ib_res->gpu_va,
        .size_dw     = 0,
        .capacity_dw = 1024,
    };
    // 4-chain intra-shader barriers (zero GL2 flush) inside a single StaticIB
    for (int i = 0; i < 4; ++i) {
        ib.emit_intra_chain_barrier();
    }
    ib.finalize();

    // Warmup + 200 timed round-trips
    constexpr uint32_t kWarmup = 20;
    constexpr uint32_t kIters  = 200;
    std::vector<double> us_samples;
    us_samples.reserve(kIters);

    for (uint32_t seq = 1; seq <= kWarmup + kIters; ++seq) {
        auto t0 = std::chrono::steady_clock::now();
        cq_ring.submit_ib_step(ib, fence_va, seq, /*send_irq=*/false);
        if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_verify_done, seq, 5'000'000u)) {
            std::cerr << "[FAIL] PM4 ComputeRing timeout at seq=" << seq
                      << " observed=" << slot->seq_verify_done
                      << " rptr=" << *cq_res->rptr << " wptr=" << *cq_res->wptr << "\n";
            drv.destroy_queue(*cq_res);
            drv.free_buffer(*ib_res);
            drv.free_buffer(*gtt_res);
            return 1;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (seq > kWarmup) {
            us_samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        }
    }
    if (!us_samples.empty()) {
        std::sort(us_samples.begin(), us_samples.end());
        std::cout << "[PASS] PM4 ComputeRing 4-chain StaticIB round-trip (" << us_samples.size() << " iters): "
                  << "min=" << us_samples.front() << " us, "
                  << "median=" << us_samples[us_samples.size() / 2] << " us, "
                  << "p95=" << us_samples[(us_samples.size() * 95) / 100] << " us\n";
    }

    // 3. Create SDMA v6 Queue & verify CONST_FILL (VRAM) -> COPY_LINEAR (VRAM->GTT) -> FENCE32
    auto sq_res = drv.create_sdma_queue(65536u);
    auto vram_res = drv.alloc_buffer(strata::kfd::MemoryDomain::VramData, 1u << 20, false); // 1 MiB VRAM
    auto dst_gtt  = drv.alloc_buffer(strata::kfd::MemoryDomain::GttCoherent, 1u << 20, true);
    if (!sq_res || !vram_res || !dst_gtt) {
        std::cerr << "[FAIL] SDMA setup failed\n";
        drv.destroy_queue(*cq_res);
        return 1;
    }
    auto sdma_ring = sq_res->as_sdma_ring();
    uint32_t sdma_pkts[64]{};
    strata::kfd::sdma6::CommandWriter sw{sdma_pkts, 64, 0};
    constexpr uint32_t kMagic = 0xDEADBEEFu;
    constexpr uint32_t kCopyBytes = 1u << 20; // 1 MiB
    // fillsize=2 -> 32-bit dword fill in SDMA v6 CONST_FILL
    sw.const_fill(vram_res->gpu_va, kMagic, kCopyBytes, /*fillsize=*/2u);
    sw.copy_linear(vram_res->gpu_va, dst_gtt->gpu_va, kCopyBytes);
    const uint64_t sdma_fence_va = gtt_res->gpu_va + offsetof(strata::kfd::GttControlSlot, seq_ctx_done);
    sw.fence32(sdma_fence_va, 1u);

    auto s0 = std::chrono::steady_clock::now();
    sdma_ring.submit_dwords(sdma_pkts, sw.count_dw);
    if (!strata::kfd::spin_wait_gtt_seq(&slot->seq_ctx_done, 1u, 50'000'000u)) {
        std::cerr << "[FAIL] SDMA v6 timeout (rptr=" << *sq_res->rptr
                  << " wptr=" << *sq_res->wptr << ")\n";
        drv.destroy_queue(*sq_res);
        drv.destroy_queue(*cq_res);
        return 1;
    }
    auto s1 = std::chrono::steady_clock::now();
    const double sdma_us = std::chrono::duration<double, std::micro>(s1 - s0).count();

    const auto* out_u32 = static_cast<const uint32_t*>(dst_gtt->host_ptr);
    uint32_t mismatches = 0;
    for (uint32_t i = 0; i < kCopyBytes / 4u; ++i) {
        if (out_u32[i] != kMagic) ++mismatches;
    }
    if (mismatches != 0) {
        std::cerr << "[FAIL] SDMA v6 data mismatch: " << mismatches
                  << " / " << (kCopyBytes / 4u)
                  << " (first=0x" << std::hex << out_u32[0] << std::dec << ")\n";
        drv.destroy_queue(*sq_res);
        drv.destroy_queue(*cq_res);
        return 1;
    }
    std::cout << "[PASS] SDMA v6 1 MiB VRAM CONST_FILL + VRAM->GTT COPY_LINEAR verified (0 mismatches, "
              << sdma_us << " us)\n";

    drv.destroy_queue(*sq_res);
    drv.destroy_queue(*cq_res);
    drv.free_buffer(*dst_gtt);
    drv.free_buffer(*vram_res);
    drv.free_buffer(*ib_res);
    drv.free_buffer(*gtt_res);
    return 0;
}
