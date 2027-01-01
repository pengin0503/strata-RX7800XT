#include "kfd_reasoning_guard.hpp"
#include "glimmer_kfd_pipeline.hpp"
#include "kfd_tree.hpp"
#include "../glimmer/glimmer_chat_template.hpp"
#include "../glimmer/glimmer_q6k_bytes.hpp"
#include "hsaco_elf_loader.hpp"
#include "kfd_driver.hpp"
#include "kfd_hsaco_registry.hpp"
#include "kfd_ioctl_abi.hpp"
#include "kfd_pf64_prefill.hpp"
#include "kfd_model_contract.hpp"
#include "kfd_rope_phase.hpp"
#include "kfd_global_kv_2bit.hpp"
#include "../glimmer/hip/glimmer_post_norm_contract.hpp"
#include <bit>
#include "kfd_hetero_2gpu.hpp"
#include "hetero_lm_partition.hpp"
#include "strata/kernels/df2_topk_sorted_runs.hpp"
#include "strata/kernels/df2_sm86_work_plan.hpp"
#include "cuda_ffn_relay.hpp"
#include "strata/quant/fp16.hpp"
#include <cmath>
#include "strata/ngram/cuda_ple_compact.hpp"
#include "strata/core/cuda_dflash2_packet.hpp"
#include "strata/core/cuda_dflash2_index.hpp"
#include "kfd_sdma_pipeline.hpp"
#include "kfd_chat_park.hpp"
#include "kfd_swa_checkpoint.hpp"
#include "kfd_http_server.hpp"
#include "pm4_ib_engine.hpp"
#include "sdma_v6_engine.hpp"
#include "vram_allocator.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <vector>

#define KFD_CHECK(cond) do { if (!(cond)) { std::cerr << "[FAIL] " #cond " at line " << __LINE__ << "\n"; std::abort(); } } while (0)

using namespace strata::kfd;

static void test_cwsr_rx7800xt() {
    abi::GpuTopology t{};
    t.simd_count = 120;
    t.simd_per_cu = 2;
    t.max_waves_per_simd = 16;
    t.num_xcc = 1;
    t.gc = {11, 0, 1};
    assert(t.cu_count() == 60u);
    assert(t.wave_count() == 1920u);
    assert(t.requires_rsrc1_priv_workaround());

    const auto cwsr = abi::compute_gfx1101_cwsr(t);
    KFD_CHECK(cwsr.wg_data_size == 0x1b6c000u);
    KFD_CHECK(cwsr.ctl_stack_size == 0x6000u);
    KFD_CHECK(cwsr.ctx_save_restore_size == 0x1b72000u);
    KFD_CHECK(cwsr.debug_memory_size == 0xf000u);
    KFD_CHECK(cwsr.total_alloc_size == 0x1b81000ull);

    // GC 11.0.4 must NOT set PRIV=1
    abi::GpuTopology t4 = t;
    t4.gc = {11, 0, 4};
    assert(!t4.requires_rsrc1_priv_workaround());
}

static void test_selected_card_vram_limit() {
    std::map<std::string, std::string> env{{"DISPLAY", ":0"}};
    auto limit = [&] {
        return requested_vram_cap_mib([&](const char* key) -> const char* {
            const auto it = env.find(key);
            return it == env.end() ? nullptr : it->second.c_str();
        });
    };
    KFD_CHECK(*limit() == 15872);
    env["STRATA_DGPU_DISPLAY"] = "YeS";
    KFD_CHECK(*limit() == 15360);
    env["STRATA_DGPU_DISPLAY"] = "0";
    env["STRATA_OS_PROFILE"] = "linux_rocm_display";
    KFD_CHECK(*limit() == 15360);
    env["STRATA_HIP_SAFE_CAP_MIB"] = "15872";
    env["STRATA_SAFE_HIP_CAP_MIB"] = "15000";
    env["STRATA_VRAM_CAP_MIB"] = "15100";
    KFD_CHECK(*limit() == 15000);
    env["STRATA_VRAM_CAP_MIB"] = "13600";
    KFD_CHECK(*limit() == 13600);
    for (const auto* key : {"STRATA_HIP_SAFE_CAP_MIB", "STRATA_SAFE_HIP_CAP_MIB", "STRATA_VRAM_CAP_MIB"}) {
        env[key] = "0";
        const auto result = limit();
        KFD_CHECK(!result && result.error().message.find(key) != std::string::npos);
        env[key] = "15872";
    }

    namespace fs = std::filesystem;
    char pattern[] = "/tmp/strata-drm-XXXXXX";
    KFD_CHECK(::mkdtemp(pattern) != nullptr);
    const fs::path drm(pattern);
    fs::create_directories(drm / "renderD129/device/drm/card1");
    fs::create_directories(drm / "card10-HDMI-A-1");
    std::ofstream(drm / "card10-HDMI-A-1/status") << "connected\n";
    fs::create_directories(drm / "card1-DP-1");
    fs::create_directories(drm / "card1-Writeback-1");
    std::ofstream(drm / "card1-Writeback-1/status") << "unknown\n";
    const auto status = drm / "card1-DP-1/status";
    std::ofstream(status) << "disconnected\n";
    KFD_CHECK(!display_on_render_device(129, drm));
    for (const auto* state : {"connected", "unknown", ""}) {
        std::ofstream(status) << state;
        KFD_CHECK(display_on_render_device(129, drm));
    }
    fs::remove(status);
    KFD_CHECK(display_on_render_device(129, drm));
    fs::remove_all(drm);
}

static void test_vram_arena_zero_swap_cap() {
    KFD_CHECK(vram_cap_mib(nullptr) == abi::kVramCapHeadlessMiB);
    KFD_CHECK(vram_cap_mib("15360") == abi::kVramCapDisplayMiB);
    KFD_CHECK(vram_cap_mib("14800") == 14800u);
    for (const auto* bad : {"", "0", "-1", "15000MB", "15873", "18446744073709551616"})
        KFD_CHECK(!vram_cap_mib(bad));
    GpuVaArena arena;
    const uint64_t cap = 64ull << 20; // 64 MiB test cap
    auto res = arena.reserve(cap);
    assert(res.has_value());

    for (bool reuse : {false, true}) {
        arena.set_va_reuse(reuse);
        auto gtt = arena.alloc_va(MemoryDomain::GttCoherent, 1);
        KFD_CHECK(gtt && !arena.reserve(cap));  // a live GTT-only VMA is not idle
        arena.release_va(MemoryDomain::GttCoherent, *gtt, 1);
        KFD_CHECK(arena.reserve(cap));
    }
    arena.set_va_reuse(false);
    auto a1 = arena.alloc_va(MemoryDomain::VramData, 32ull << 20);
    assert(a1.has_value());
    assert((*a1 & (abi::kGpuPageSize - 1ull)) == 0);
    const auto busy = arena.reserve(2 * cap);
    KFD_CHECK(!busy && busy.error().code == KfdErrc::ArenaBusy && busy.error().sys_errno == EBUSY);
    KFD_CHECK(arena.vram_cap_bytes() == cap && arena.vram_used_bytes() == (32ull << 20));

    auto a2 = arena.alloc_va(MemoryDomain::VramData, 40ull << 20);
    assert(!a2.has_value());
    assert(a2.error().code == KfdErrc::VramCapExceeded);
    assert(arena.vram_used_bytes() == (32ull << 20));

    // The driver places the executable and scratch partitions in VRAM too.
    KFD_CHECK(arena.alloc_va(MemoryDomain::ExecutableHsaco, 1));
    KFD_CHECK(arena.vram_used_bytes() == (32ull << 20) + abi::kGpuPageSize);
    KFD_CHECK(!arena.alloc_va(MemoryDomain::ScratchRing, 32ull << 20));
    KFD_CHECK(arena.alloc_va(MemoryDomain::ScratchRing, (32ull << 20) - abi::kGpuPageSize));
    const auto control = arena.alloc_va(MemoryDomain::GttCoherent, 1);
    KFD_CHECK(control);
    arena.release_va(MemoryDomain::GttCoherent, *control, 1);
    KFD_CHECK(arena.vram_used_bytes() == cap);
    KFD_CHECK(!arena.alloc_va(MemoryDomain::ExecutableHsaco, 1));
    arena.release_vram_accounting(cap);
    KFD_CHECK(!arena.alloc_va(MemoryDomain::VramData, UINT64_MAX));
    KFD_CHECK(!arena.alloc_va(MemoryDomain::VramData, 0));
    KFD_CHECK(!arena.alloc_va(MemoryDomain::VramData, 1, 3));
    KFD_CHECK(arena.vram_used_bytes() == 0);

    // Exhaust virtual addresses without allocating physical pages. A failed
    // allocation must not leave a charge on the VRAM ledger.
    KFD_CHECK(arena.reserve(GpuVaArena::kVramSlabBytes));
    KFD_CHECK(arena.alloc_va(MemoryDomain::VramData, GpuVaArena::kVramSlabBytes));
    arena.release_vram_accounting(GpuVaArena::kVramSlabBytes);
    auto exhausted = arena.alloc_va(MemoryDomain::VramData, 1);
    KFD_CHECK(!exhausted && exhausted.error().code == KfdErrc::VaArenaExhausted);
    KFD_CHECK(arena.vram_used_bytes() == 0);
}

static void test_fp16_activation_bytes() {
    // PF512 fused FFNs write to the gate buffer. PF128 must still fit the
    // separate PF64 FFN tail, which is larger than 128 hidden rows.
    KFD_CHECK(fp16_activation_bytes(512, 6656, 19968, true) == 6815744);
    KFD_CHECK(fp16_activation_bytes(128, 6656, 19968, true) == 2555904);
    // A single unfused layer needs all intermediate rows. A narrow split
    // still needs full-width hidden rows, including both halves of Tree32.
    KFD_CHECK(fp16_activation_bytes(512, 6656, 19968, false) == 20447232);
    KFD_CHECK(fp16_activation_bytes(512, 6656, 4096, true) == 6815744);
    KFD_CHECK(fp16_activation_bytes(32, 6656, 256, false) == 425984);
}

static void test_elf64_loader_and_relocations() {
    // Build minimal synthetic ELF64 EM_AMDGPU image with 1 PT_LOAD (PF_X)
    std::vector<uint8_t> elf_buf(256 + 512, 0);
    Elf64_Ehdr eh{};
    std::memcpy(eh.e_ident, ELFMAG, SELFMAG);
    eh.e_ident[EI_CLASS] = ELFCLASS64;
    eh.e_ident[EI_DATA]=ELFDATA2LSB;eh.e_ident[EI_VERSION]=EV_CURRENT;
    eh.e_ident[EI_OSABI]=64;eh.e_ident[EI_ABIVERSION]=3;eh.e_flags=0x46;
    eh.e_version=EV_CURRENT;eh.e_type=ET_DYN;eh.e_ehsize=sizeof(eh);
    eh.e_machine = EM_AMDGPU;
    eh.e_phoff = sizeof(Elf64_Ehdr);
    eh.e_phentsize = sizeof(Elf64_Phdr);
    eh.e_phnum = 1;
    std::memcpy(elf_buf.data(), &eh, sizeof(eh));

    Elf64_Phdr ph{};
    ph.p_type = PT_LOAD;
    ph.p_flags = PF_R | PF_X;
    ph.p_offset = 256;
    ph.p_vaddr = 0x1000;
    ph.p_filesz = 512;
    ph.p_memsz = 512;
    ph.p_align = 256;
    std::memcpy(elf_buf.data() + sizeof(Elf64_Ehdr), &ph, sizeof(ph));

    std::vector<uint8_t> backing;
    auto loaded = elf::load_hsaco_pt_load(elf_buf, [&](uint64_t sz, uint64_t /*align*/) {
        backing.assign(sz, 0xCC);
        return std::pair<uint64_t, uint8_t*>{0x7000'0000'0000ull, backing.data()};
    });
    assert(loaded.has_value());
    assert(loaded->alloc_size >= 512u + elf::kGfx11CodeEndTailBytes);
    assert((loaded->gpu_base_va & 0xFFull) == 0);
    KFD_CHECK(loaded->host_ptr[512] == 0u); // default loader clears the image padding
    std::vector<uint8_t> pre_zeroed_backing;
    auto prezeroed = elf::load_hsaco_pt_load(elf_buf, [&](uint64_t sz, uint64_t /*align*/) {
        pre_zeroed_backing.assign(sz, 0xCC);
        return std::pair<uint64_t, uint8_t*>{0x7100'0000'0000ull, pre_zeroed_backing.data()};
    }, /*memory_pre_zeroed=*/true);
    KFD_CHECK(prezeroed.has_value());
    // The allocator already cleared the image, so only PT_LOAD bytes change.
    KFD_CHECK(prezeroed->host_ptr[512] == 0xCCu);
    KFD_CHECK(prezeroed->host_ptr[0] == 0u);

    // Verify R_AMDGPU_RELATIVE64 (B + A)
    Elf64_Rela r{};
    r.r_offset = 0x1008;
    r.r_info = ELF64_R_INFO(0, elf::kR_AMDGPU_RELATIVE64);
    r.r_addend = 0x40;
    KFD_CHECK(elf::apply_rela_entry(*loaded, r, 0).has_value());
    uint64_t patched = 0;
    std::memcpy(&patched, loaded->host_ptr + (0x1008 - loaded->min_vaddr), 8);
    KFD_CHECK(patched == loaded->load_bias + 0x40);

    // Verify zero-scratch gate
    elf::AmdhsaKernelDescriptor kd{};
    kd.group_segment_fixed_size = 32768;
    kd.private_segment_fixed_size = 0;
    KFD_CHECK(elf::validate_gfx1101_descriptor(kd).has_value());
    kd.private_segment_fixed_size = 16;
    KFD_CHECK(!elf::validate_gfx1101_descriptor(kd).has_value());
}

static void test_pm4_ib_and_sdma6_packets() {
    std::array<uint32_t, 512> ib_mem{};
    pm4::StaticIB ib{ib_mem.data(), 0x1'0000'0000ull, 0u, static_cast<uint32_t>(ib_mem.size())};

    pm4::KernelDispatchDesc kd{};
    kd.entry_va = 0x2'0000'0100ull;
    kd.rsrc1 = pm4::RSRC1_PRIV_GFX1101;
    kd.rsrc2 = (16u << 15);
    kd.wave32 = true;
    const uint32_t sgprs[2] = {0xDEAD'BEEFu, 0x0000'0001u};

    ib.emit_dispatch(kd, 60, 1, 1, 256, 1, 1, sgprs);
    ib.emit_intra_chain_barrier();
    // Tree verification must stop before injection. Prompt rows use the
    // longer stream at the same address with just one completion fence.
    const auto projection = ib.finalized_prefix();
    KFD_CHECK(projection.size_dw % 8 == 0 && projection.size_dw == ib.size_dw);
    KFD_CHECK(projection.gpu_va == ib.gpu_va && projection.cpu_ptr == ib.cpu_ptr);
    ib.emit_dispatch(kd, 60, 1, 1, 256, 1, 1, sgprs);
    ib.finalize();
    assert((ib.size_dw & 7u) == 0u);
    const auto dispatches = [](const pm4::StaticIB& stream) {
        return std::count(stream.cpu_ptr, stream.cpu_ptr + stream.size_dw,
                          pm4::pkt3(pm4::OP_DISPATCH_DIRECT, 4u));
    };
    KFD_CHECK(dispatches(projection) == 1 && dispatches(ib) == 2);
    {
        // Five capture dispatches interleaved with six target segments.
        // The last segment can stop at the KV prefix or include logits.
        std::array<uint32_t, 2048> code{};
        pm4::StaticIB full{code.data(), 0x1'ffff'ff00ull, 0u, code.size()};
        std::array<pm4::IbRange, 5> captures{};
        for (auto& hole : captures) {
            full.emit_dispatch(kd, 60, 1, 1, 256, 1, 1, sgprs);
            full.emit_intra_chain_barrier();
            full.finalize();
            hole.begin = full.size_dw;
            full.emit_dispatch(kd, 13, 512, 1, 128, 1, 1, sgprs);
            full.finalize();
            hole.end = full.size_dw;
        }
        full.emit_dispatch(kd, 60, 1, 1, 256, 1, 1, sgprs);
        const auto kv_only = full.finalized_prefix();
        full.emit_dispatch(kd, 256, 1, 1, 64, 1, 1, sgprs);
        full.finalize();
        const auto original = code;
        std::array<uint32_t, 64> packets{};
        volatile uint64_t wp = 0, doorbell = 0;
        pm4::ComputeRing ring{packets.data(), 63u, &wp, &doorbell, 47};
        for (const auto& stream : {kv_only, full}) {
            const auto first = ring.put_dw;
            KFD_CHECK(ring.submit_skipping(stream, captures, 0x2000, 33u));
            KFD_CHECK(wp == first + 32 && doorbell == wp);
            auto word = [&](unsigned n) { return packets[(first + n) & 63]; };
            uint32_t from = 0;
            for (unsigned i = 0; i < 6; ++i) {
                const auto to = i < 5 ? captures[i].begin : stream.size_dw;
                KFD_CHECK(word(4*i) == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3, 0));
                const auto addr = uint64_t(word(4*i+1)) | (uint64_t(word(4*i+2)) << 32);
                KFD_CHECK(addr == full.gpu_va + from * 4);
                KFD_CHECK(word(4*i+3) == (pm4::IB_VALID | (to - from)));
                if (i < 5) from = captures[i].end;
            }
            KFD_CHECK(word(24) == pm4::pkt3(pm4::OP_RELEASE_MEM, 7, 0));
            KFD_CHECK(word(29) == 33 && code == original);
        }
        // A compressed-store step must drain eviction and all target
        // spans with just one final release, even across a ring wrap.
        const pm4::StaticIB evict{code.data(), 0x3'0000'0800ull, 16u, 16u};
        for (const bool skip : {true, false}) {
            const auto first = ring.put_dw;
            const auto holes = std::span<const pm4::IbRange>(captures).first(skip ? 5 : 0);
            KFD_CHECK(ring.submit_skipping(kv_only, holes, 0x2000, 34u, &evict));
            const unsigned release = skip ? 28 : 8;
            KFD_CHECK(wp == first + release + 8 && doorbell == wp);
            auto word = [&](unsigned n) { return packets[(first + n) & 63]; };
            KFD_CHECK(word(0) == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3, 0));
            KFD_CHECK(word(1) == 0x800 && word(2) == 3 && word(3) == (pm4::IB_VALID | 16u));
            KFD_CHECK(word(4) == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3, 0));
            KFD_CHECK(word(5) == uint32_t(kv_only.gpu_va) && word(6) == 1u);
            KFD_CHECK(word(7) == (pm4::IB_VALID | (skip ? captures[0].begin : kv_only.size_dw)));
            KFD_CHECK(word(release) == pm4::pkt3(pm4::OP_RELEASE_MEM, 7, 0));
            KFD_CHECK(word(release + 5) == 34u && code == original);
        }
        const auto before = packets;
        pm4::ComputeRing small{packets.data(), 31u, &wp, &doorbell, ring.put_dw};
        KFD_CHECK(!small.submit_skipping(kv_only, captures, 0x2000, 35u, &evict));
        KFD_CHECK(small.put_dw == ring.put_dw && packets == before);
        auto invalid = evict;
        invalid.size_dw = 0;
        KFD_CHECK(!ring.submit_skipping(kv_only, {}, 0x2000, 35u, &invalid));
        const auto old_wp = ring.put_dw;
        captures.back().end = kv_only.size_dw;
        KFD_CHECK(!ring.submit_skipping(kv_only, captures, 0x2000, 35u, &evict));
        KFD_CHECK(packets == before);
        KFD_CHECK(wp == old_wp && ring.put_dw == old_wp && doorbell == old_wp);
        KFD_CHECK(dispatches(full) == 12);
    }
    {
        std::array<uint32_t, 64> packets{};
        volatile uint64_t write = 0, doorbell = 0;
        pm4::ComputeRing ace{packets.data(), 63u, &write, &doorbell};
        KFD_CHECK(ace.submit_wait_ib_step(0x1000, 7, ib, 0x2000, 8));
        KFD_CHECK(doorbell == 19 && write == 19); // WAIT, one combined IB, RELEASE
        KFD_CHECK((packets[10] & pm4::IB_SIZE_MASK) == ib.size_dw);
        KFD_CHECK(ace.submit_wait_ib_step(0x1000, 9, projection, 0x2000, 10));
        KFD_CHECK((packets[29] & pm4::IB_SIZE_MASK) == projection.size_dw);
    }

    // Verify ZERO GL2_WB | GL2_INV inside intra-chain ACQUIRE_MEM
    bool found_acq = false;
    for (uint32_t i = 0; i + 7 < ib.size_dw; ++i) {
        if (ib_mem[i] == pm4::pkt3(pm4::OP_ACQUIRE_MEM, 7u)) {
            found_acq = true;
            const uint32_t gcr = ib_mem[i + 7];
            KFD_CHECK(gcr == pm4::ACQ_GCR_INTRA_SHADER);
            KFD_CHECK((gcr & (pm4::ACQ_GCR_GL2_WB | pm4::ACQ_GCR_GL2_INV)) == 0u);
        }
    }
    KFD_CHECK(found_acq);

    // Verify ComputeRing single-doorbell IB submit
    std::array<uint32_t, 64> ring_mem{};
    volatile uint64_t wptr = 0, db = 0;
    pm4::ComputeRing ring{ring_mem.data(), 63u, &wptr, &db, 0ull};
    KFD_CHECK(ring.submit_ib_step(ib, 0x3'0000'0000ull, 42ull, false));
    assert(wptr == 12ull && db == 12ull); // 4 DW IB + 8 DW RELEASE_MEM
    assert(ring_mem[0] == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3u, 0x00u));
    assert((ring_mem[3] & pm4::IB_VALID) != 0u);

    {
        std::array<uint32_t, 64> barrier{};
        volatile uint64_t write = 0, doorbell = 0;
        pm4::ComputeRing compute{barrier.data(), 63u, &write, &doorbell};
        KFD_CHECK(compute.submit_release(0x300000000ull, 42u));
        KFD_CHECK(write == 8 && doorbell == 8);
        KFD_CHECK(std::equal(barrier.begin(), barrier.begin()+8, ring_mem.begin()+4));
        KFD_CHECK((barrier[1] & pm4::REL_GCR_GL2_WB) && (barrier[1] & pm4::REL_GCR_GL2_INV));
    }

    // A split-tap submission must fit in full, even when it straddles a wrap.
    volatile uint64_t read_dw = 6;
#if STRATA_HAS_LINUX_KFD_IOCTL_H
    KfdQueue q{};
    q.ring_buf.host_ptr = ring_mem.data();
    q.ring_size_bytes = sizeof(ring_mem);
    q.wptr = &wptr;
    q.rptr = &read_dw;
    q.doorbell64 = &db;
    auto paired = q.as_compute_ring();
#else
    pm4::ComputeRing paired{ring_mem.data(), 63u, &wptr, &db, 0ull, &read_dw};
#endif
    paired.put_dw = 64 + 52;
    const auto untouched = ring_mem;
    KFD_CHECK(!paired.submit_ib_pair_step(ib, 0x1000, 1, false, ib, 0x1004, 2, true));
    KFD_CHECK(paired.put_dw == 116 && wptr == 12 && db == 12 && ring_mem == untouched);
    read_dw = 52;
    KFD_CHECK(paired.submit_ib_pair_step(ib, 0x1000, 1, false, ib, 0x1004, 2, true));
    KFD_CHECK(paired.put_dw == 140 && wptr == 140 && db == 140);
    KFD_CHECK(ring_mem[52] == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3u, 0u));
    KFD_CHECK(ring_mem[0] == ring_mem[52]);

    // Verify SDMA v6 decode step sequence (COPY + FENCE64 + POLL + COPY + FENCE64 + TRAP)
    std::array<uint32_t, 64> sdma_mem{};
    sdma6::CommandWriter sw{sdma_mem.data(), static_cast<uint32_t>(sdma_mem.size()), 0u};
    sdma6::TimelineSignals sig{0x4'0000'0000ull, 0x4'0000'0040ull, 0x4'0000'0080ull};
    sdma6::emit_decode_step_sdma(sw, 0x5'0000'0000ull, 0x6'0000'0000ull, 128u,
                                 0x6'0000'0100ull, 0x5'0000'0100ull, sig, 7ull);
    // 7 (copy) + 8 (fence64) + 6 (poll) + 7 (copy) + 8 (fence64) + 2 (trap) = 38 DW
    assert(sw.count_dw == 38u);
    assert((sdma_mem[0] & 0xFFu) == sdma6::OP_COPY);
    assert(sdma_mem[1] == 127u); // bytes - 1
    assert(((sdma_mem[7] >> 16) & 0x7u) == sdma6::MTYPE_UC);

    // Verify SDMA CONST_FILL CPV is bit 28
    std::array<uint32_t, 8> fill_mem{};
    sdma6::CommandWriter fw{fill_mem.data(), 8u, 0u};
    fw.const_fill(0x7'0000'0000ull, 0u, 4096u, 0u, 0u, /*cpv=*/true);
    assert(fw.count_dw == 5u);
    assert((fill_mem[0] & 0xFFu) == sdma6::OP_CONST_FILL);
    assert(((fill_mem[0] >> 28) & 1u) == 1u);
    assert(fill_mem[4] == 4095u);
}

static void test_adjacent_sdma_uploads() {
    // Delay all copies until the fence wait to expose early staging slot reuse.
    std::array<uint8_t, 16> staging{};
    std::array<uint8_t, 24> dest{};
    dest.fill(99);
    std::array<SdmaStagingSlot, 2> slots{{
        {staging.data(), 0x1000, 8}, {staging.data() + 8, 0x1008, 8},
    }};
    volatile uint32_t fence = UINT32_MAX - 1;
    std::vector<std::array<uint32_t, 11>> packets;
    size_t retired = 0;
    bool timeout = false;
    SdmaTelemetryCounters counters;
    SdmaStagingRing ring(slots, &fence, 0x3000,
        [&](const uint32_t* pkt, uint32_t count) {
            KFD_CHECK(count == 11);
            std::copy_n(pkt, count, packets.emplace_back().begin());
        },
        [&](uint32_t seq) {
            if (timeout) return false;
            while (retired < packets.size()) {
                const auto& pkt = packets[retired++];
                KFD_CHECK(pkt[1] < 8 && pkt[5] >= 0x2000 && pkt[5] + pkt[1] < 0x2018);
                KFD_CHECK(pkt[3] == 0x1000 || pkt[3] == 0x1008 || pkt[3] == 0x200c);
                const auto* src = pkt[3] < 0x2000 ? staging.data() + (pkt[3] - 0x1000)
                                                  : dest.data() + (pkt[3] - 0x2000);
                std::memcpy(dest.data() + (pkt[5] - 0x2000), src, pkt[1] + 1);
                fence = pkt[10];
                if (fence == seq) return true;
            }
            return false;
        }, &counters);

    uint8_t values[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    KFD_CHECK(!ring.upload_tensor(values, UINT64_MAX - 1, 3));
    KFD_CHECK(ring.upload_tensor(values, 0x2000, 3));
    values[0] = 42;
    KFD_CHECK(ring.upload_tensor(values + 3, 0x2003, 7)); // cross slot
    KFD_CHECK(ring.upload_tensor(values, 0x200c, 2));     // preserve gap
    KFD_CHECK(ring.upload_tensor(values + 7, 0x200e, 2));
    KFD_CHECK(ring.copy_back(0x200c, 0x2010, 4));
    KFD_CHECK(ring.upload_tensor(values + 3, 0x2014, 2));
    KFD_CHECK(ring.upload_tensor(values + 6, 0x2015, 2)); // overlap
    timeout = true;
    KFD_CHECK(!ring.flush_all());
    timeout = false;
    KFD_CHECK(ring.flush_all());
    constexpr std::array<uint8_t, 24> expected{
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 99, 99, 42, 2, 8, 9, 42, 2, 8, 9, 4, 7, 8, 99};
    KFD_CHECK(dest == expected);
    KFD_CHECK(packets.size() == 6 && retired == packets.size()); // five uploads and one repack
    KFD_CHECK(counters.snapshot().bytes_copied == 18);
    KFD_CHECK(counters.snapshot().copy_packets == 5);
}

static void test_tree16() {
    using namespace strata::glimmer::df2_tree;
    int32_t ids[15][16]{}, primary[15]{}, target[16]{};
    float scores[15][16]{};
    for (int i = 0; i < 15; ++i) {
        for (int j = 0; j < 16; ++j) {
            ids[i][j] = 100 * (i + 1) + j;
            scores[i][j] = -50.f * static_cast<float>(j);
        }
        primary[i] = ids[i][0];
        target[i] = primary[i];
    }
    auto chain = build_draft_tree(9, primary, ids, scores, 6.f);
    KFD_CHECK(validate_tree_invariants(chain));
    KFD_CHECK(chain.tokens == build_chain_tree16(9, primary).tokens);
    KFD_CHECK(verify_zero_entropy_tree16_greedy(chain, target).accepted_len == 16);
    scores[0][1] = 0.f;
    KFD_CHECK(build_draft_tree(9, primary, ids, scores, 5.f).tokens == chain.tokens);
    const auto tree = build_draft_tree(9, primary, ids, scores, 2.f);
    KFD_CHECK(validate_tree_invariants(tree));
    KFD_CHECK(tree.num_nodes == 16);
    for (int i = 0; i < 16; ++i) target[i] = 100 * (tree.depth[i] + 1);
    target[0] = 101;
    const auto path = verify_zero_entropy_tree16_greedy(tree, target);
    KFD_CHECK(path.accepted_len >= 3);
    KFD_CHECK(path.accepted_tokens[0] == 101);
    KFD_CHECK(path.accepted_node_indices[1] > 1);
    for (unsigned i = 1; i < path.accepted_len; ++i)
        KFD_CHECK(tree.parent[path.accepted_node_indices[i]] == path.accepted_node_indices[i-1]);
    target[0] = 777;
    KFD_CHECK(verify_zero_entropy_tree16_greedy(tree, target).accepted_len == 1);
}

// Model the physical write-before-attention ordering, including padding.
// Every visible key must still name its absolute position after a wrap.
static void test_prompt_ring() {
    constexpr int window = 2048;
    for (bool tree : {false, true}) {
        for (int n : {2047, 2048, 2049, 2056, 2063, 2064, 2065, 4133}) {
            for (int spare : {0, 16}) {
                const int ctx = n + spare;
                std::vector<int> ring(prompt_kv_capacity(window, ctx), -1);
                const auto cap = static_cast<int>(ring.size());
                for (int pos = 0; pos < n;) {
                    const int live = parallel_prompt_rows(n - pos, ctx - pos, tree);
                    const int width = live == 1 ? 1 : prompt_tile_width(live);
                    KFD_CHECK(live > 0 && live <= width && pos + width <= ctx);
                    KFD_CHECK(live == width || (tree && pos + live == n));
                    for (int j = 0; j < width; ++j) ring[(pos + j) % cap] = pos + j;
                    for (int key = std::max(0, pos + 1 - window); key < pos + live; ++key)
                        KFD_CHECK(ring[key % cap] == key);
                    pos += live;
                }
            }
        }
    }
}


static void test_muse_reasoning_guard() {
    using RG = strata::kfd::MuseReasoningGuard;
    // Compile-time reserve & hard_cap monotonicity checks (Theorem 69)
    static_assert(RG::compute_effective_reserve(2048, 384) == 384);
    static_assert(RG::compute_effective_reserve(1024, 384) == 256);
    static_assert(RG::compute_effective_reserve(64, 384) == 32);
    static_assert(RG::compute_hard_cap(2048, 384) == 1664);
    static_assert(RG::compute_hard_cap(1024, 256) == 768);

    // 1. Inert when disabled (raw fixed-length prompt parity)
    {
        strata::kfd::MuseReasoningGuardConfig cfg{};
        cfg.enabled = false;
        cfg.max_tokens = 128;
        RG g(cfg);
        constexpr int32_t batch[4] = {10, 20, 30, 40};
        const auto dec = g.evaluate_speculative_batch(batch);
        KFD_CHECK(!dec.triggered && dec.commit_k == 4 && !g.has_forced_tokens());
    }

    // The direct-answer template ends in "assistant to=user". Neither a
    // short budget nor a repeated span may restart a visible answer.
    for (int budget : {24, 96, 512}) {
        strata::kfd::MuseReasoningGuardConfig cfg{};
        cfg.enabled = true;
        cfg.max_tokens = budget;
        RG g(cfg);
        for (int i = 0; i < budget; ++i) {
            KFD_CHECK(g.ingest_token(100 + i % 8) == strata::kfd::ReasoningGuardTrigger::None);
        }
        KFD_CHECK(!g.has_forced_tokens() && g.think_steps() == 0);
    }

    // If a self channel opens, commit the last prediction before the
    // bridge. Its last token remains pending for the next decode.
    {
        strata::kfd::MuseReasoningGuardConfig cfg{};
        cfg.enabled = true;
        cfg.max_tokens = 24;
        RG g(cfg);
        constexpr int32_t batch[] = {RG::kTokStart, RG::kTokAssistant,
            RG::kTokSpaceTo, RG::kTokEqSelf, RG::kTokMessage, 42};
        const auto dec = g.evaluate_speculative_batch(batch);
        KFD_CHECK(dec.triggered && dec.commit_k == 5);
        int32_t anchor = batch[dec.commit_k - 1];
        KFD_CHECK(!g.advance_forced(anchor, [](int32_t) { return false; }));
        for (size_t i = 0; i < RG::kNormalBridge.size(); ++i) {
            const int32_t expected = i ? RG::kNormalBridge[i - 1] : RG::kTokMessage;
            KFD_CHECK(g.advance_forced(anchor, [&](int32_t in) { return in == expected; }));
            KFD_CHECK(anchor == RG::kNormalBridge[i]);
        }
        KFD_CHECK(!g.has_forced_tokens());
        cfg.max_tokens = 10;
        RG short_run(cfg);
        KFD_CHECK(!short_run.evaluate_speculative_batch(batch).triggered);
    }

    // 2. HardCap triggers mid-speculative-batch and truncates commit_k = i* + 1 <= k
    {
        strata::kfd::MuseReasoningGuardConfig cfg{};
        cfg.enabled = true;
        cfg.start_in_thinking = true;
        cfg.max_tokens = 100; // reserve=32, hard_cap=min(85, 68)=68
        cfg.reserve_tokens = 384;
        RG g(cfg);
        KFD_CHECK(g.effective_reserve() == 32);
        KFD_CHECK(g.hard_cap() == 68);
        for (int i = 0; i < 65; ++i) {
            KFD_CHECK(g.ingest_token(1000 + i) == strata::kfd::ReasoningGuardTrigger::None);
        }
        constexpr int32_t batch[6] = {1, 2, 3, 4, 5, 6}; // triggers on index 2 (total=68)
        const auto dec = g.evaluate_speculative_batch(batch);
        KFD_CHECK(dec.triggered);
        KFD_CHECK(dec.trigger == strata::kfd::ReasoningGuardTrigger::HardCap);
        KFD_CHECK(dec.commit_k == 3);
        KFD_CHECK(g.has_forced_tokens());
        int bridge_cnt = 0;
        while (g.has_forced_tokens()) {
            const int32_t tok = g.pop_forced_token();
            KFD_CHECK(tok == RG::kNormalBridge[static_cast<size_t>(bridge_cnt)]);
            ++bridge_cnt;
        }
        KFD_CHECK(bridge_cnt == 6);
        KFD_CHECK(g.state() == strata::kfd::ReasoningChannelState::Answered);
    }

    // 3. Repeat-8-gram loop detection + tool-enabled 4-token bridge
    {
        strata::kfd::MuseReasoningGuardConfig cfg{};
        cfg.enabled = true;
        cfg.start_in_thinking = true;
        cfg.tool_enabled = true;
        cfg.max_tokens = 512; // min_t_ratio*512 = 128, min_think_steps = 128
        RG g(cfg);
        // Feed 120 unique tokens first
        for (int i = 0; i < 120; ++i) {
            KFD_CHECK(g.ingest_token(5000 + i) == strata::kfd::ReasoningGuardTrigger::None);
        }
        // Now repeat an 8-gram 4 times (32 tokens -> total 152 >= 128)
        bool fired = false;
        for (int rep = 0; rep < 4 && !fired; ++rep) {
            for (int k = 0; k < 8 && !fired; ++k) {
                const auto trig = g.ingest_token(9000 + k);
                if (trig == strata::kfd::ReasoningGuardTrigger::Repeat8Gram) fired = true;
            }
        }
        KFD_CHECK(fired);
        int bridge_cnt = 0;
        while (g.has_forced_tokens()) {
            const int32_t tok = g.pop_forced_token();
            KFD_CHECK(tok == RG::kToolBridge[static_cast<size_t>(bridge_cnt)]);
            ++bridge_cnt;
        }
        KFD_CHECK(bridge_cnt == 4);
        KFD_CHECK(g.ban_eq_self_next_step());

        // The scalar and speculative paths share this acceptance operation.
        // A different channel makes every prediction after the root stale.
        const int before = g.total_generated();
        constexpr int32_t wrong[] = {RG::kTokEqSelf, RG::kTokMessage, 12, 13};
        constexpr int32_t allowed[] = {123, RG::kTokEqSelf, 17, 18};
        for (size_t n : {1u, 4u}) {
            auto blocked = g;
            KFD_CHECK(blocked.accept_predictions({}).empty());
            KFD_CHECK(blocked.ban_eq_self_next_step());
            const auto out = blocked.accept_predictions(std::span(wrong).first(n));
            KFD_CHECK(out.size() == 1 && out.front() == RG::kTokEqUser);
            KFD_CHECK(!blocked.ban_eq_self_next_step() && blocked.total_generated() == before + 1);
            KFD_CHECK(blocked.accept_predictions(wrong).front() == RG::kTokEqSelf);
            auto pass = g;
            const auto kept = pass.accept_predictions(std::span(allowed).first(n));
            KFD_CHECK(kept.data() == allowed && kept.size() == n);
            KFD_CHECK(!pass.ban_eq_self_next_step());
            KFD_CHECK(pass.accept_predictions(wrong).front() == RG::kTokEqSelf);
        }
    }
}

static void test_board_vram_budget() {
    constexpr uint64_t mib = 1ull << 20;
    constexpr uint64_t cap = 15872 * mib;
    KFD_CHECK(available_vram_budget(cap, 0) == cap);
    KFD_CHECK(available_vram_budget(cap, cap) == 0);
    KFD_CHECK(available_vram_budget(cap, cap + mib) == 0);
    const auto room = available_vram_budget(cap, 1200 * mib);
    KFD_CHECK(room == 14672 * mib);
    const auto plan = [room](uint32_t blocks) {
        return hetero::HeteroSplitPlan::compute(19968, blocks, true, 11826 * mib,
                                               7059 * mib, room, 12000 * mib);
    };
    const auto automatic = plan(0);
    KFD_CHECK(automatic.enabled && automatic.split_blocks == 30);
    KFD_CHECK(!plan(22).enabled && !plan(29).enabled);
    KFD_CHECK(plan(30).enabled && plan(30).split_blocks == 30);
}

static void test_k_quant_bytes() {
    // Walk every low/high byte combination with different neighbours.
    // Q4/Q5 stay unsigned. Q6 centers each output byte in [-32, 31].
    for (uint32_t i = 0; i < 65536; ++i) {
        const auto lo = (i & 255u) * 0x01010101u ^ 0xb4ef008au;
        const auto hi = (i >> 8) * 0x01010101u ^ 0xff02937cu;
        for (unsigned plane = 0; plane < 8; ++plane) {
            const auto q4 = cuda_ffn::Tile8Codes<false>(lo, hi, plane);
            const auto q5 = cuda_ffn::Tile8Codes<true>(lo, hi, plane);
            for (unsigned k = 0; k < 32; k += 8) {
                const auto nibble = (lo >> (k + 4 * (plane % 2))) & 15;
                const auto high = (hi >> (k + plane)) & 1;
                KFD_CHECK(q4[k / 8] == nibble);
                KFD_CHECK(q5[k / 8] == nibble + 16 * high);
            }
        }
        for (unsigned group = 0; group < 4; ++group) {
            const unsigned l = group < 2 ? 0 : 4;
            const unsigned h = group * 2;
            const auto packed = strata::glimmer::unpack_q6k_bytes(lo, hi, l, h);
            for (unsigned k = 0; k < 32; k += 8) {
                const int low = (lo >> (k + l)) & 15;
                const int high = (hi >> (k + h)) & 3;
                KFD_CHECK(static_cast<int8_t>(packed >> k) == low + 16 * high - 32);
            }
        }
    }
}

static void test_reusable_rope_phase() {
    using namespace strata::glimmer::rope_phase;
    constexpr RopePhaseGeometry good{32,2,128,true,true,true};
    using Stage=QkPrefixStage;
    for(int failure:{-1,0,1,2,3}){
        std::vector<int> event;
        auto op=[&](int n){event.push_back(n);return n!=failure;};
        auto done=[&](Stage x){event.push_back(10+static_cast<int>(x));};
        auto publish=[&]{event.push_back(20);};
        const bool ok=emit_qk_prefix_partition([&]{return op(0);},[&]{return op(1);},
            publish,[&]{return op(2);},[&]{return op(3);},done);
        const std::vector<int> full{0,10,1,11,20,2,12,3,13};
        const auto it=failure<0?full.end():std::find(full.begin(),full.end(),failure)+1;
        KFD_CHECK(ok==(failure<0));
        KFD_CHECK(event==std::vector<int>(full.begin(),it));
    }

    // Exercise the real StaticIB prefix view as used by row/WMMA builds,
    // including its alignment padding and actual intra-chain barriers.
    std::array<uint32_t,128> packets{};
    pm4::StaticIB full{packets.data(),0x10000,0,static_cast<uint32_t>(packets.size())},partial{};
    auto emit_marker=[&](uint32_t v){full.emit(v);return true;};
    KFD_CHECK(emit_qk_prefix_partition([&]{return emit_marker(0xa1b2c301u);},
        [&]{return emit_marker(0xa1b2c302u);},[&]{partial=full.finalized_prefix();},
        [&]{return emit_marker(0xa1b2c303u);},[&]{return emit_marker(0xa1b2c304u);},
        [&](Stage){full.emit_intra_chain_barrier();}));
    KFD_CHECK(partial.cpu_ptr==full.cpu_ptr&&partial.gpu_va==full.gpu_va);
    KFD_CHECK(partial.size_dw%8==0&&partial.size_dw<full.size_dw);
    KFD_CHECK(std::find(packets.begin(),packets.begin()+partial.size_dw,0xa1b2c301u)!=packets.begin()+partial.size_dw);
    KFD_CHECK(std::find(packets.begin(),packets.begin()+partial.size_dw,0xa1b2c302u)!=packets.begin()+partial.size_dw);
    KFD_CHECK(std::find(packets.begin(),packets.begin()+partial.size_dw,0xa1b2c303u)==packets.begin()+partial.size_dw);
    KFD_CHECK(std::find(packets.begin(),packets.begin()+partial.size_dw,0xa1b2c304u)==packets.begin()+partial.size_dw);
    for(uint32_t rows:{1u,8u,16u,64u,128u,512u}){
        constexpr uint64_t address=0x10000,pos=0x2000;
        const uint64_t bytes=uint64_t(rows)*64*8;
        const auto plan=rope_phase_plan(true,true,good,rows,address,bytes,pos);
        const auto kv_plan=qk_cache_only_plan(true,true,good,rows,false,true);
        KFD_CHECK(kv_plan&&kv_plan->heads==34&&kv_plan->rows==rows);
        KFD_CHECK(!qk_cache_only_plan(true,true,good,rows,true,true));
        KFD_CHECK(!qk_cache_only_plan(true,true,good,rows,false,false));
        KFD_CHECK(!qk_cache_only_plan(false,true,good,rows,false,true));
        KFD_CHECK(!qk_cache_only_plan(true,false,good,rows,false,true));
        auto varied=good;varied.same_theta=false;
        KFD_CHECK(qk_cache_only_plan(true,true,varied,rows,false,true));
        varied.linear=false;
        KFD_CHECK(!qk_cache_only_plan(true,true,varied,rows,false,true));
        const auto split=qk_prefix_split_plan(true,true,good,rows,true,true);
        KFD_CHECK(bool(split)==(rows>1));
        if(split){
            KFD_CHECK(split->kv.first==32&&split->kv.count==2&&split->q.first==0&&split->q.count==32);
            for(uint32_t b=0;b<34;b++){
                const bool kv=b>=split->kv.first&&b<split->kv.first+split->kv.count;
                const bool q=b>=split->q.first&&b<split->q.first+split->q.count;
                KFD_CHECK(kv!=q); // exactly one producer for every head
            }
        }
        KFD_CHECK(!qk_prefix_split_plan(false,true,good,rows,true,true));
        KFD_CHECK(!qk_prefix_split_plan(true,false,good,rows,true,true));
        KFD_CHECK(!qk_prefix_split_plan(true,true,good,rows,false,true));
        KFD_CHECK(!qk_prefix_split_plan(true,true,good,rows,true,false));
        KFD_CHECK(!qk_prefix_split_plan(true,true,varied,rows,true,true));
        KFD_CHECK(plan&&plan->rows==rows&&plan->heads==34&&plan->bytes==bytes);
        KFD_CHECK(!rope_phase_plan(false,true,good,rows,address,bytes,pos));
        KFD_CHECK(!rope_phase_plan(true,false,good,rows,address,bytes,pos));
        KFD_CHECK(!rope_phase_plan(true,true,good,rows,address,bytes-1,pos));
        KFD_CHECK(!rope_phase_plan(true,true,good,rows,address+1,bytes,pos));
        KFD_CHECK(!rope_phase_plan(true,true,good,rows,address,bytes,pos+1));
        for(int variant=0;variant<4;variant++){
            auto bad=good;
            if(variant==0)bad.head_dim=256;
            if(variant==1)bad.interleaved=false;
            if(variant==2)bad.linear=false;
            if(variant==3)bad.same_theta=false;
            KFD_CHECK(!rope_phase_plan(true,true,bad,rows,address,bytes,pos));
        }
        for(int first:{0,1,2031,2047,2048,32768,524287})for(uint32_t r=0;r<rows;r++){
            KFD_CHECK(linear_position(first,r)==first+static_cast<int>(r));
            for(int pair=0;pair<64;pair++){
                KFD_CHECK(phase_index(r,pair)==size_t(r)*64+pair);
                // Original angle and rotation arithmetic versus shared
                // phase arithmetic. CPU test is not a physical GPU claim.
                float theta=-std::log2(500000.0f)/64.f;
                float old_angle=static_cast<float>(first+int(r))*exp2f(theta*float(pair));
                float new_angle=phase_angle(theta,first+int(r),pair);
                KFD_CHECK(std::bit_cast<uint32_t>(old_angle)==std::bit_cast<uint32_t>(new_angle));
                float so,co,sn,cn;
                sincosf(old_angle,&so,&co);sincosf(new_angle,&sn,&cn);
                float y0=float(pair)/19.f,y1=float(r)/31.f;
                auto z=rotate(y0,y1,sn,cn);
                KFD_CHECK(std::bit_cast<uint32_t>(z.first)==std::bit_cast<uint32_t>(y0*co-y1*so));
                KFD_CHECK(std::bit_cast<uint32_t>(z.second)==std::bit_cast<uint32_t>(y1*co+y0*so));
            }
        }
    }
    uint64_t slots=0;
    for(int cap:{1,32,2048,2080,4096,65536,-1})for(int pos=0;pos<524288;pos+=31){
        const int global=cap<0&&pos>=64?64+((pos-64)&2047):pos;
        KFD_CHECK(linear_kv_slot(pos,cap,false)==global);
        if(cap>0)KFD_CHECK(linear_kv_slot(pos,cap,true)==pos%cap);
        else KFD_CHECK(linear_kv_slot(pos,cap,true)==-1);
        ++slots;
    }
    KFD_CHECK(linear_kv_slot(-1,2048,true)==-1);
    KFD_CHECK(linear_kv_slot(10,0,true)==-1);
    std::cout<<"linear QK cache slots: "<<slots<<" positions/caps exact\n";
    KFD_CHECK(linear_position(-1,0)==-1);
    KFD_CHECK(linear_position(INT32_MAX,1)==-1);
    KFD_CHECK(!rope_phase_plan(true,true,good,513,0x10000,1u<<20,0x2000));
    KFD_CHECK(!rope_phase_plan(true,true,good,1,UINT64_MAX-7,512,0x2000));
}
static void test_ffn_down_inputs() {
    using strata::glimmer::df2_hip::postnorm_i8_input;
    auto round=[](float x){ return std::bit_cast<uint16_t>(_Float16(x)); };
    auto expand=[](uint16_t x){ return float(std::bit_cast<_Float16>(x)); };
    unsigned witnesses=0;
    for(uint32_t h=0;h<65536u;h++){
        if((h&0x7fffu)>0x7c00u)continue;
        const float center=expand(static_cast<uint16_t>(h));
        for(float y:{center,std::nextafter(center,0.f),std::nextafter(center, INFINITY)}) {
            uint16_t out=0xdead;
            const float expected=postnorm_i8_input<false>(y,&out,round,expand);
            const float elided=postnorm_i8_input<true>(y,nullptr,round,expand);
            const float legacy_no_output=postnorm_i8_input<false>(y,nullptr,round,expand);
            KFD_CHECK(std::bit_cast<uint32_t>(expected)==std::bit_cast<uint32_t>(elided));
            KFD_CHECK(out==round(y));
            KFD_CHECK(std::bit_cast<uint32_t>(legacy_no_output)==std::bit_cast<uint32_t>(y));
            witnesses+=(std::bit_cast<uint32_t>(expected)!=std::bit_cast<uint32_t>(y));
        }
    }
    KFD_CHECK(witnesses>1000u);
    std::cout<<"postnorm rounding: "<<witnesses<<" F32 inputs require preserved half conversion\n";
    // Legacy materialization/cast and the new optional-output helper agree
    // over mixed, F16-only and packed-only input demand for varied shapes.
    using strata::glimmer::df2_hip::packed_activation_scale_index;
    uint64_t compared=0;
    for(int H:{32,96,256,288,6656})for(int rows:{1,8,16}){
        std::vector<float> x(H),w(H);
        std::vector<uint16_t> staged(H),fused(H);
        std::vector<float> trial(H),scale(static_cast<size_t>(H/32)*rows,-1.f);
        for(int row=0;row<rows;row++){
            for(int i=0;i<H;i++){
                x[i]=float(((i*113+row*17)%1031)-515)/79.0f;
                w[i]=float(((i*97+row*31)%371)-185)/63.0f;
            }
            // Compute a shared CPU inverse RMS to isolate epilogue parity.
            // Device reductions use the same source reduction sequence,
            // but physical numerical identity is still a board gate.
            float ss[256]{};
            for(int t=0;t<256;t++)for(int i=t;i<H;i+=256)ss[t]+=x[i]*x[i];
            float total=0;
            for(int i=0;i<256;i++)total+=ss[i];
            const float inv=1.f/std::sqrt(total/static_cast<float>(H)+1e-5f);
            for(int i=0;i<H;i++){
                const float y=x[i]*inv*w[i];
                staged[i]=round(y);
                trial[i]=postnorm_i8_input<true>(y,&fused[i],round,expand);
                KFD_CHECK(staged[i]==fused[i]);
                KFD_CHECK(std::bit_cast<uint32_t>(expand(staged[i]))==std::bit_cast<uint32_t>(trial[i]));
            }
            for(int blk=0;blk<H/32;blk++){
                float a=0,b=0;
                for(int i=blk*32;i<(blk+1)*32;i++){
                    a=std::max(a,std::abs(expand(staged[i])));
                    b=std::max(b,std::abs(trial[i]));
                }
                KFD_CHECK(a==b);
                const auto idx=packed_activation_scale_index(blk,rows,row);
                KFD_CHECK(idx==static_cast<size_t>(blk)*rows+row&&scale[idx]<0.f);
                scale[idx]=a/127.0f;
                for(int i=blk*32;i<(blk+1)*32;i++){
                    const float ref=std::nearbyint(expand(staged[i])*(a>0?127.f/a:0.f));
                    const float actual=std::nearbyint(trial[i]*(b>0?127.f/b:0.f));
                    KFD_CHECK(ref==actual);
                    ++compared;
                }
            }
        }
        for(float v:scale)KFD_CHECK(v>=0.f);
    }
    std::cout<<"entry norm host epilogues: "<<compared<<" values exact\n";


    constexpr uint32_t types[]={12,13,14,18,21,8,2,3,20,0xffffffffu};
    for(unsigned a:types)for(unsigned b:types)for(unsigned c:types)for(unsigned d:types){
        const bool all_iq=(a==18||a==21)&&(b==18||b==21)&&(c==18||c==21)&&(d==18||d==21);
        const auto fp16=[](uint32_t t){return t==2||t==3||t==8||t==20||(t>=12&&t<=14);};
        const bool all_fp16=fp16(a)&&fp16(b)&&fp16(c)&&fp16(d);
        auto demand=row_activation_demand(a,b,c,d);
        KFD_CHECK(demand.packed_only()==all_iq);
        KFD_CHECK(demand.f16_only()==all_fp16);
        KFD_CHECK(row_postnorm_half_only(true,true,false,demand)==all_iq);
        KFD_CHECK(!row_postnorm_half_only(false,true,false,demand));
        KFD_CHECK(!row_postnorm_half_only(true,false,false,demand));
        KFD_CHECK(!row_postnorm_half_only(true,true,true,demand));
        for(bool request:{false,true})for(bool f16_available:{false,true})for(bool pack_available:{false,true}){
            const auto plan=entry_norm_output_plan(request,f16_available,pack_available,demand,true);
            const bool use=request&&demand.valid&&(demand.packed?pack_available:f16_available);
            KFD_CHECK(plan.fused==use);
            KFD_CHECK(!plan.fused||(plan.write_f16==demand.f16&&plan.write_i8==demand.packed));
            KFD_CHECK(!entry_norm_output_plan(request,f16_available,pack_available,demand,false).fused);
        }
    }

    // A packed epilogue can reuse idle scratch only when actual byte
    // ranges are large enough and do not alias any live F32 reader.
    constexpr PackedEpilogueView input{0x100000, 4096*4*16},
        second{0x200000,4096*4*16},out{0x300000,4096*16},
        scales{0x400000,4096*16/8};
    for(int m:{1,8,16})for(int k:{32,96,128,4096}){
        const auto p=packed_epilogue_plan(true,m,k,input,{},out,scales,false);
        KFD_CHECK(p&&p->gx==uint32_t((k+127)/128)&&p->gy==uint32_t(m));
        KFD_CHECK(packed_epilogue_plan(true,m,k,input,second,out,scales,true));
        KFD_CHECK(!packed_epilogue_plan(false,m,k,input,second,out,scales,true));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,second,input,scales,true));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,second,out,out,true));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,second,out,second,true));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,{0,0},out,scales,true));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,{},out,{scales.va,1},false));
        KFD_CHECK(!packed_epilogue_plan(true,m,k,input,{},out,{UINT64_MAX-1,64},false));
    }
    KFD_CHECK(!packed_epilogue_plan(true,1,31,input,{},out,scales,false));
    KFD_CHECK(!packed_epilogue_plan(true,INT32_MAX,4096,input,{},out,scales,false));
    using strata::glimmer::df2_hip::packed_silu_value;
    uint64_t silu_checks=0;
    for(float g:{-100.f,-88.001f,-88.f,-87.999f,-1.f,-0.f,0.f,1.f,87.999f,88.f,88.001f,100.f})
    for(float u:{-127.f,-1.f,0.f,1.f,127.f}){
        const float s=(g< -88.f)?0.0f:((g>88.f)?g:g/(1.0f+exp2f(-g*1.44269504088896340736f)));
        KFD_CHECK(std::bit_cast<uint32_t>(packed_silu_value(g,u))==std::bit_cast<uint32_t>(s*u));
        ++silu_checks;
    }
    for(int t=0;t<65536;t++){
        const float g=static_cast<float>((t*137)%27731-13865)/97.f;
        const float u=static_cast<float>((t*47)%2129-1064)/53.f;
        const float old=((g< -88.f)?0.f:((g>88.f)?g:g/(1.f+exp2f(-g*1.44269504088896340736f))))*u;
        const auto v=packed_silu_value(g,u);
        KFD_CHECK(round(v)==round(old));
        ++silu_checks;
    }
    const auto legacy_silu=ffn_down_inputs(18u,false,0x500000,input.va,second.va);
    const auto silu_plan=packed_epilogue_plan(true,16,4096,input,second,out,scales,true);
    const auto fused_silu=packed_silu_outputs(legacy_silu,silu_plan);
    KFD_CHECK(!fused_silu.f16&&fused_silu.i8==out.va&&fused_silu.scale==scales.va);
    KFD_CHECK(packed_silu_outputs(legacy_silu,{}).f16==legacy_silu.f16);
    const auto already_fused=ffn_down_inputs(18u,true,0x500000,input.va,second.va);
    KFD_CHECK(packed_silu_outputs(already_fused,silu_plan).i8==already_fused.i8);
    std::cout<<"SiLU packed half rounding: "<<silu_checks<<" values exact\n";
    KFD_CHECK(!needs_iq3_input(12u, 13u));
    KFD_CHECK(!needs_iq3_input(12u, 13u, 14u, 12u));
    for (auto iq : {18u, 21u}) {
        KFD_CHECK(needs_iq3_input(iq, 12u));
        KFD_CHECK(needs_iq3_input(12u, iq));
        KFD_CHECK(needs_iq3_input(12u, 13u, iq, 14u));
        KFD_CHECK(needs_iq3_input(12u, 13u, 14u, iq));
    }
    constexpr uint64_t fp16 = 0x1000, gate = 0x2000, up = 0x3000;
    for (auto qt : {12u, 13u, 14u, 18u, 21u}) {
        const bool packed = qt == 18u || qt == 21u;
        for (bool fused_iq3 : {false, true}) {
            const auto out = ffn_down_inputs(qt, fused_iq3, fp16, gate, up);
            KFD_CHECK(out.f16 == ((packed && fused_iq3) ? 0u : fp16));
            KFD_CHECK(out.i8 == (packed ? gate : 0u));
            KFD_CHECK(out.scale == (packed ? up : 0u));
            KFD_CHECK(out.needs_quantize() == (packed && !fused_iq3));
        }
    }
}

static void test_mma_outputs() {
    using namespace cuda_ffn;
    // One 128-thread CTA combines four adjacent m16n8 fragments. Check
    // every tail, including a second CTA along M, against scalar stores.
    for (int mt : {1, 2, 4}) {
        for (int m = 1; m <= 16 * mt + 1; ++m) {
            constexpr int n = 256;
            std::vector<int> hits(m * n);
            for (int base = 0; base < m; base += 16 * mt)
                for (int x = 0; x < n / 32; ++x)
                    for (int tid = 0; tid < 128; ++tid)
                        for (int part = 0; part < mt; ++part)
                            for (int half = 0; half < 2; ++half) {
                                const int row = base + MmaOutput::row(tid, part, half);
                                const int col = x * 32 + MmaOutput::column(tid);
                                KFD_CHECK(row == base + part * 16 + (tid % 32) / 4 + half * 8);
                                KFD_CHECK(col == x * 32 + (tid / 32) * 8 + (tid % 4) * 2);
                                if (row >= m) continue;
                                ++hits[row * n + col];
                                ++hits[row * n + col + 1];
                            }
            for (int count : hits) KFD_CHECK(count == 1);
        }
    }
    // Each 16-lane float2 transaction must visit all 32 banks once.
    int tile[16][32]{};
    for (int first = 0; first < 128; first += 16) {
        bool banks[32]{};
        for (int tid = first; tid < first + 16; ++tid) {
            const int r = MmaOutput::row(tid, 0, 0);
            const int c = MmaOutput::column(tid);
            const int slot = MmaOutput::shared_column(r, c);
            KFD_CHECK(slot >= 0 && slot < 32 && slot % 2 == 0);
            for (int j = 0; j < 2; ++j) {
                KFD_CHECK(!banks[slot + j]);
                banks[slot + j] = true;
                for (int row : {r, r + 8}) tile[row][slot + j] = row * 32 + c + j + 1;
            }
        }
    }
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 32; ++c)
            KFD_CHECK(tile[r][MmaOutput::shared_column(r, c)] == r * 32 + c + 1);
}

static void test_hetero_relay_boundary_safety() {
    using namespace hetero;
    KFD_CHECK(valid_hetero_upload_phase(true,false));
    KFD_CHECK(!valid_hetero_upload_phase(false,false));
    KFD_CHECK(!valid_hetero_upload_phase(true,true));
    KFD_CHECK(valid_hetero_step(HeteroStepMode::I8_F32,1,64,64,512,1,0,false));
    KFD_CHECK(valid_hetero_step(HeteroStepMode::I8_F16,512,64,64,512,1,511,true));
    KFD_CHECK(valid_hetero_step(HeteroStepMode::I8_F32,32,63,64,512,0,0,true));
    KFD_CHECK(!valid_hetero_step(static_cast<HeteroStepMode>(255),1,64,64,512,0,0,true));
    KFD_CHECK(!valid_hetero_step(HeteroStepMode::I8_F32,1,64,64,512,-1,0,true));
    KFD_CHECK(!valid_hetero_step(HeteroStepMode::I8_F32,1,64,64,512,1,INT32_MAX,true));
    KFD_CHECK(!valid_hetero_step(HeteroStepMode::I8_F32,32,63,64,512,1,0,true));
    KFD_CHECK(!valid_hetero_step(HeteroStepMode::I8_F32,32,64,64,512,0,1,true));
    KFD_CHECK(!valid_hetero_step(HeteroStepMode::I8_F32,33,64,64,512,33,0,true));
    KFD_CHECK(!valid_hetero_lm_pair(0.0f,-1,128,32));
    KFD_CHECK(!valid_hetero_lm_pair(0.0f,160,128,32));
    KFD_CHECK(!valid_hetero_lm_pair(std::numeric_limits<float>::quiet_NaN(),130,128,32));
    KFD_CHECK(valid_hetero_lm_pair(-std::numeric_limits<float>::infinity(),128,128,32));
    KFD_CHECK(valid_hetero_lm_pair(0.0f,INT32_MAX,INT32_MAX,1));
    KFD_CHECK(!valid_hetero_lm_pair(0.0f,INT32_MAX,INT32_MAX,2));
    KFD_CHECK(nv_wins_hetero_lm(1.0f,12,1.0f,15));
    KFD_CHECK(!nv_wins_hetero_lm(1.0f,15,1.0f,12));
    KFD_CHECK(!HeteroGttLayout::compute(-256,32,512).total_bytes);
    KFD_CHECK(!HeteroGttLayout::compute(4097,32,512).total_bytes);
    KFD_CHECK(!HeteroGttLayout::compute(4096,0,512).total_bytes);
    KFD_CHECK(!HeteroGttLayout::compute(INT32_MAX-255,INT32_MAX,INT32_MAX).total_bytes);
    KFD_CHECK(HeteroGttLayout::compute(6656,32,512).total_bytes>0);
    // Actual combined-prefill final-tail recipe: preserve the physical
    // AMD tile and every original live CUDA chunk's size and ordering.
    constexpr auto full_gtt=HeteroGttLayout::compute(4096,32,512);
    constexpr auto compact_gtt=HeteroGttLayout::compute(4096,32,512,true);
    static_assert(full_gtt.return_capacity_bytes==8ull*1024*1024);
    static_assert(compact_gtt.return_capacity_bytes==4ull*1024*1024);
    static_assert(full_gtt.total_bytes-compact_gtt.total_bytes==8ull*1024*1024);
    static_assert(trimmed_prefill_relay_rows(512,365,64,false)==384);
    static_assert(trimmed_prefill_relay_rows(512,275,64,false)==320);
    static_assert(trimmed_prefill_relay_rows(512,275,128,true)==384);
    static_assert(trimmed_prefill_relay_rows(128,33,64,false)==128);
    static_assert(omitted_relay_bytes(4096,512,320,HeteroStepMode::I8_F16)==2457600);
    constexpr WindowKvPlan wrapped{2048,2560};
    static_assert(tail_room(4096,8192,wrapped,512,false)==0);
    static_assert(tail_room(4096,8192,{2048,2559},512,true)==0);
    for(int rem:{48,127,255,511}) {
        int room=tail_room(4096,8192,wrapped,512,true);
        auto merged=dual_prefill_tail(rem,room,512);
        KFD_CHECK(merged.live==rem && pf64_tile_width(merged.live,512)<=room);
    }
    auto limited=dual_prefill_tail(48,tail_room(4096,4144,wrapped,512,true),512);
    KFD_CHECK(limited.live<48 && pf64_tile_width(limited.live,512)<=48);
    int reaches=0;
    for (int max_tile:{64,128,256,512})
      for (int batch:{64,128,256})
        for (int live=33;live<=max_tile;++live)
          for (bool pf384:{false,true}) {
            const auto tail=dual_prefill_tail(live,max_tile,max_tile,pf384);
            if(tail.live!=live)continue;
            const int physical=pf64_tile_width(live,max_tile,pf384);
            const int r=trimmed_prefill_relay_rows(physical,live,batch,batch>64);
            KFD_CHECK(r>=live&&r<=physical);
            if(r==physical)continue;
            ++reaches;
            const CudaRelayChunkPlan a(physical,batch,batch>64),b(r,batch,batch>64);
            KFD_CHECK(b.count()>=2&&b.count()<a.count());
            for(int i=0;i<b.count();++i)
              KFD_CHECK(a.chunk(i).offset==b.chunk(i).offset&&a.chunk(i).rows==b.chunk(i).rows);
          }
    KFD_CHECK(reaches>0);
    {
        ScopedHeteroLayerUpload upload;
        std::string err;
        std::atomic<bool> started{false},allow{false};
        KFD_CHECK(upload.start(true,[&](std::string&) {
            started.store(true,std::memory_order_release);
            while(!allow.load(std::memory_order_acquire))std::this_thread::yield();
            return true;
        },err));
        while(!started.load(std::memory_order_acquire))std::this_thread::yield();
        KFD_CHECK(!upload.start(true,[](std::string&){return true;},err));
        allow.store(true,std::memory_order_release);
        KFD_CHECK(upload.finish(err));
        KFD_CHECK(upload.start(true,[](std::string& e){e="injected upload failure";return false;},err));
        KFD_CHECK(!upload.finish(err)&&err=="injected upload failure");
        KFD_CHECK(!upload.start(false,[](std::string& e){e="serial failure";return false;},err)&&err=="serial failure");
        std::atomic<bool> drained{false};
        {
            ScopedHeteroLayerUpload early;
            KFD_CHECK(early.start(true,[&](std::string&){drained.store(true);return true;},err));
        }
        KFD_CHECK(drained.load());
    }


    std::vector<uint8_t> raw(256*2,7),a{1,2},b{3,4};
    const auto af=a,bf=b;
    KFD_CHECK(!slice_ffn_down_raw(raw.data(),12,1,512,256,a,a));
    KFD_CHECK(a==af&&b==bf);
    auto upload=[](const uint8_t*,uint64_t,uint64_t){KFD_CHECK(false);return true;};
    KFD_CHECK(!upload_weight_rows(upload,nullptr,0,1,1,1));
    KFD_CHECK(!upload_weight_rows(upload,raw.data(),UINT64_MAX,2,1,1));
    KFD_CHECK(!upload_weight_rows(upload,raw.data(),0,2,2,1));
}

static void test_cuda_ffn_execution_safety() {
    using namespace cuda_ffn;
    constexpr auto pmax=uint64_t(std::numeric_limits<ptrdiff_t>::max());
    KFD_CHECK(weight_upload_span_valid(4,16,32));
    KFD_CHECK(weight_upload_span_valid(4,16,0));
    KFD_CHECK(weight_upload_span_valid(1,16,pmax));
    KFD_CHECK(!weight_upload_span_valid(2,16,pmax));
    KFD_CHECK(!weight_upload_span_valid(2,16,pmax+1));
    KFD_CHECK(!weight_upload_span_valid(pmax,16,16));
    KFD_CHECK(!weight_upload_span_valid(4,16,15));
    KFD_CHECK(!weight_upload_span_valid(0,16,16));
    KFD_CHECK(!weight_upload_span_valid(1,0,0));
    KFD_CHECK(ffn_upload_resident_fits(100,20,30,40,10));
    KFD_CHECK(!ffn_upload_resident_fits(UINT64_MAX-10,1,2,3,5));
    KFD_CHECK(!ffn_upload_resident_fits(0,UINT64_MAX,1,0,0));
    KFD_CHECK(!ffn_upload_resident_fits(0,1,2,UINT64_MAX,0));
    KFD_CHECK(valid_cuda_ffn_geometry(1,256,256,1));
    KFD_CHECK(valid_cuda_ffn_geometry(64,6656,6144,256));
    KFD_CHECK(!valid_cuda_ffn_geometry(0,256,256,1));
    KFD_CHECK(!valid_cuda_ffn_geometry(1,0,256,1));
    KFD_CHECK(!valid_cuda_ffn_geometry(1,257,256,1));
    KFD_CHECK(!valid_cuda_ffn_geometry(1,256,256,0));
    KFD_CHECK(!valid_cuda_ffn_geometry(1,256,256,65536));
    KFD_CHECK(!valid_cuda_ffn_geometry(1,65536*256,256,1)); // repack grid.y overflow
    KFD_CHECK(!valid_cuda_ffn_geometry(1,65535*256,256,256)); // int kernel index overflow
    KFD_CHECK(valid_cuda_ffn_geometry(1,65535*256,256,1));
    ExecutionFaultLatch state;
    KFD_CHECK(state.ready());
    {
        ExecutionAttempt op(state);
        op.complete();
    }
    KFD_CHECK(state.ready());
    {
        ExecutionAttempt op(state);
        // enqueue/event/fence failure returns before completing
    }
    KFD_CHECK(!state.ready());
    state.reset();
    KFD_CHECK(state.ready());
    // Batch pointer offsets checked before reading caller memory.
    KFD_CHECK(valid_cuda_ffn_host_rows(256,512,4));
    KFD_CHECK(!valid_cuda_ffn_host_rows(0,512,4));
    KFD_CHECK(!valid_cuda_ffn_host_rows(1,-1,4));
}

static void test_cuda_wide_compact_layout() {
    using namespace hetero;
    for(int batch:{16,64,128,256,512})for(bool requested:{false,true})
     for(bool extended:{false,true})for(bool preserve:{false,true}) {
        const bool expected=requested&&(batch<=64||(extended&&preserve&&(batch==128||batch==256)));
        KFD_CHECK(select_cuda_compact_scratch(batch,requested,extended,preserve)==expected);
    }
    for(uint32_t rows:{128u,256u})for(uint32_t width:{256u,6144u}) {
        const CudaFfnIntermediateLayout layout{rows,width};
        const uint64_t e=uint64_t(rows)*width;
        KFD_CHECK(layout.total_bytes(false,true)-layout.total_bytes(true,false)==9*e+e/8);
        KFD_CHECK(layout.total_bytes(false,true)-layout.total_bytes(true,true)==e+e/8);
        const HeteroExecutionShape full{4096,52,rows,false,true};
        const HeteroExecutionShape compact{4096,52,rows,true,false};
        KFD_CHECK(full.valid()&&compact.valid());
        KFD_CHECK(full.cuda_scratch_bytes(width)-compact.cuda_scratch_bytes(width)==9*e+e/8);
        KFD_CHECK(full.cuda_host_bytes()==compact.cuda_host_bytes());
        // Stream comp is serial across chunks. For either output type
        // the *live* code and scale spans are disjoint at the max-batch
        // scale offset, including a 1-row partial tail.
        for(uint32_t m:{1u,17u,64u,128u,256u})if(m<=rows) {
            const uint64_t code_live=uint64_t(m)*width;
            const uint64_t scale_live=uint64_t(m)*(width/32)*4;
            const uint64_t half_live=2*code_live;
            KFD_CHECK(code_live<=layout.i8_bytes());
            KFD_CHECK(layout.i8_bytes()+scale_live<=layout.compact_bytes());
            KFD_CHECK(half_live<=layout.compact_bytes());
        }
    }
}

static void test_cuda_relay_batch_plan() {
    using namespace hetero;
    KFD_CHECK(requested_cuda_relay_batch(nullptr)==64);
    KFD_CHECK(requested_cuda_relay_batch("")==64);
    KFD_CHECK(requested_cuda_relay_batch("64")==64);
    KFD_CHECK(requested_cuda_relay_batch("128")==128);
    KFD_CHECK(requested_cuda_relay_batch("256")==256);
    for(const char* bad:{"0","1","65","512","128x"," 128","-128","0128"})
        KFD_CHECK(requested_cuda_relay_batch(bad)==0);
    KFD_CHECK(effective_cuda_relay_batch(256,32)==64);
    KFD_CHECK(effective_cuda_relay_batch(256,128)==128);
    KFD_CHECK(effective_cuda_relay_batch(256,512)==256);
    KFD_CHECK(effective_cuda_relay_batch(128,256)==128);
    KFD_CHECK(effective_cuda_relay_batch(65,512)==0);
    for(int rows=1;rows<=2048;++rows)for(int batch:{64,128,256}) {
        const CudaRelayChunkPlan p(rows,batch,batch>64);
        KFD_CHECK(p.valid() && p.count()>0);
        int total=0;
        for(int i=0;i<p.count();++i) {
            const auto c=p.chunk(i);
            KFD_CHECK(c.offset==total && c.rows>0 && c.rows<=batch);
            if(batch>64 && rows>64 && c.rows%64)
                KFD_CHECK(i+1==p.count() && c.rows==rows%64);
            total+=c.rows;
        }
        KFD_CHECK(total==rows);
        const auto old_tail=CudaRelayChunkPlan(rows,64,false).chunk((rows-1)/64);
        if(rows%64)KFD_CHECK(p.chunk(p.count()-1).rows==old_tail.rows);
    }
    KFD_CHECK(CudaRelayChunkPlan(512,64,false).count()==8);
    KFD_CHECK(CudaRelayChunkPlan(512,128,true).count()==4);
    KFD_CHECK(CudaRelayChunkPlan(512,256,true).count()==2);
    KFD_CHECK(CudaRelayChunkPlan(129,256,true).count()==2);
    KFD_CHECK(CudaRelayChunkPlan(129,256,true).chunk(1).rows==1);
    KFD_CHECK(CudaRelayChunkPlan(96,128,true).chunk(1).rows==32);
    KFD_CHECK(CudaRelayChunkPlan(96,128,false).count()==1); // legacy explicit standalone batch
    constexpr HeteroExecutionShape old{4096,52,64,false,true};
    constexpr HeteroExecutionShape wide{4096,52,256,false,true};
    constexpr HeteroExecutionShape compact{4096,52,256,true,false};
    KFD_CHECK(old.valid()&&wide.valid()&&compact.valid());
    KFD_CHECK(wide.cuda_scratch_bytes(6144)==4*old.cuda_scratch_bytes(6144));
    KFD_CHECK(wide.cuda_host_bytes()>(old.cuda_host_bytes()));
    KFD_CHECK(wide.relay_bytes(512,true)==old.relay_bytes(512,true));
    KFD_CHECK(wide.cuda_chunks(513)==3 && old.cuda_chunks(513)==9);
}

static void test_cuda_iq4nl_q41_contract() {
    using namespace cuda_ffn;
    KFD_CHECK(kGgmlIq4Nl==20&&raw_block_bytes(kGgmlIq4Nl)==144);
    KFD_CHECK(kGgmlQ4_1==3&&raw_block_bytes(kGgmlQ4_1)==160);
    KFD_CHECK(!is_supported_quant(kGgmlIq4Nl,true,true,false,true));
    KFD_CHECK(!is_supported_quant(kGgmlQ4_1,true,true,true,false));
    KFD_CHECK(is_supported_quant(kGgmlIq4Nl,false,false,true,false));
    KFD_CHECK(is_supported_quant(kGgmlQ4_1,false,false,false,true));
    KFD_CHECK(!is_supported_quant(255,true,true,true,true));
    KFD_CHECK(ffn_quant::matrix_bytes(kGgmlIq4Nl,256,512)==256u*288u);
    KFD_CHECK(ffn_quant::matrix_bytes(kGgmlQ4_1,256,512)==256u*320u);
    KFD_CHECK(!ffn_quant::matrix_bytes(kGgmlQ4_1,256,32));
    KFD_CHECK(!ampere_fuse_q6_gu(true,kGgmlIq4Nl,kGgmlQ6K));
    KFD_CHECK(!ampere_fuse_q6_gu(true,kGgmlQ6K,kGgmlQ4_1));
    constexpr uint32_t types[]{kGgmlQ4_0,kGgmlQ8_0,kGgmlIq4Nl,kGgmlQ4_1};
    for(auto a:types)for(auto b:types) {
        KFD_CHECK(ampere_block32_pair(a,b));
        KFD_CHECK(!ampere_needs_generic_gu(false,1,a,b,false));
        KFD_CHECK(ampere_block32_mma_share_eligible(32,a,b));
    }
    uint32_t visited=0;
    for(auto qt:types) {
        KFD_CHECK(visit_block32(qt,[&](auto t){visited=decltype(t)::value;}));
        KFD_CHECK(visited==qt);
    }
    KFD_CHECK(!visit_block32(255,[&](auto){KFD_CHECK(false);}));
    // IQ4_NL is the same compact wire reordering as Q4_0, but canonical
    // nonlinear lookup, never q-8; retain both nibbles for every lane.
    constexpr uint32_t packed_ref[]{0xBFAD9881u,0xF6EADDCFu,0x26190D01u,0x71594535u};
    for(int group=0;group<4;++group)KFD_CHECK(Iq4NlCodebook::packed_word(group)==packed_ref[group]);
    for(unsigned word_byte=0;word_byte<256;++word_byte)for(int h=0;h<2;++h)for(int i=0;i<4;++i) {
        const int q=(word_byte>>(4*h))&15;
        KFD_CHECK(Q4Tile8::raw_nibble(word_byte<<(i*8),h,i)==q);
        KFD_CHECK(Iq4NlCodebook::value(q)==static_cast<int8_t>(packed_ref[q/4]>>(8*(q%4))));
    }
    // Model PRMT selectors independently, including sign-replication bit,
    // for all 16-bit nibble patterns in both halves of the lane word.
    auto perm=[](uint32_t a,uint32_t b,uint32_t sel) {
        const uint64_t bytes=uint64_t(a)|(uint64_t(b)<<32);
        uint32_t out=0;
        for(int i=0;i<4;++i) {
            const uint32_t k=(sel>>(i*4))&15;
            uint32_t v=(bytes>>((k&7)*8))&255;
            if(k&8)v=(v&128)?255:0;
            out|=v<<(8*i);
        }
        return out;
    };
    for(uint32_t i=0;i<65536;++i) {
        const uint32_t q=i|((i^0x9bad)<<16),lo=Iq4NlSelectors::low(q),hi=Iq4NlSelectors::high(q);
        const auto t0=perm(perm(packed_ref[0],packed_ref[1],lo),perm(packed_ref[2],packed_ref[3],lo),hi);
        const auto t1=perm(perm(packed_ref[0],packed_ref[1],lo>>16),perm(packed_ref[2],packed_ref[3],lo>>16),hi>>16);
        for(int half=0;half<2;++half) {
            const auto code=perm(t0,t1,half?0x7531:0x6420);
            for(int k=0;k<4;++k)KFD_CHECK(int(static_cast<int8_t>(code>>(k*8)))==
                Iq4NlCodebook::value((q>>(k*8+half*4))&15));
        }
    }
    // Independently check FP16 round-to-nearest value expansion and
    // the affine fma identity for all wire scales, signed zero, extrema,
    // overflow and independently nonfinite minima.
    using strata::quant::fp16_to_fp32;using strata::quant::fp32_to_fp16;
    constexpr uint16_t mins[]{0,0x8000,1,0x8001,0x3c00,0xbc00,0x7bff,0xfbff,0x7c00,0x7e01};
    auto finite=[](uint16_t h){const float v=fp16_to_fp32(h);return std::isfinite(v)?v:0.f;};
    for(unsigned h=0;h<65536;++h) {
        const float d=finite(uint16_t(h));
        for(int q=0;q<16;++q) {
            const float nonlinear=d*float(Iq4NlCodebook::value(q));
            KFD_CHECK(fp32_to_fp16(nonlinear)==std::bit_cast<uint16_t>(static_cast<_Float16>(nonlinear)));
            for(uint16_t mb:mins) {
                const float m=finite(mb);
                volatile float product=d*float(q);
                const float split=product+m,fused=std::fma(d,float(q),m);
                KFD_CHECK(fp32_to_fp16(split)==fp32_to_fp16(fused));
                KFD_CHECK(fp32_to_fp16(fused)==std::bit_cast<uint16_t>(static_cast<_Float16>(fused)));
            }
        }
    }
    std::array<uint8_t,Q41Tile8::tile_bytes> raw{},tile{},roundtrip{};
    std::array<unsigned,Q41Tile8::tile_bytes> rs{},ts{};
    for(size_t i=0;i<raw.size();++i)raw[i]=static_cast<uint8_t>(i*37+(i>>2));
    auto move=[&](size_t a,size_t b) {
        KFD_CHECK(a<raw.size()&&b<tile.size());++rs[a];++ts[b];
        tile[b]=raw[a];roundtrip[a]=tile[b];
    };
    for(int s=0;s<8;++s)for(int lane=0;lane<32;++lane) {
        const int row=lane/4,k4=lane%4;
        if(k4==0)for(int i=0;i<2;++i) {
            move(Q41Tile8::raw_offset(row,1,0,s)+i,Q41Tile8::scale_offset(s,row)+i);
            move(Q41Tile8::raw_offset(row,1,0,s)+2+i,Q41Tile8::min_offset(s,row)+i);
        }
        for(int i=0;i<4;++i)
            move(Q41Tile8::raw_offset(row,1,0,s)+4+Q41Tile8::code_index(k4,i),Q41Tile8::word_offset(s,lane)+i);
    }
    KFD_CHECK(raw==roundtrip);
    for(size_t i=0;i<raw.size();++i)KFD_CHECK(rs[i]==1&&ts[i]==1);
    for(int r=0;r<32;++r)for(int kb=0;kb<3;++kb)for(int s=0;s<8;++s)
        KFD_CHECK(Q41Tile8::raw_offset(r,3,kb,s)==(size_t(r)*24+kb*8+s)*20);
}

static void test_cuda_block32_shared_x_contract() {
    using namespace cuda_ffn;
    constexpr uint8_t uuid_bytes[]{0x12,0x34,0x56,0x78,0x90,0xab,0xcd,0xef,0x01,0x23,0x45,0x67,0x89,0xab,0xcd,0xef};
    constexpr uint8_t no_uuid[16]{};
    KFD_CHECK(cuda_gpu_uuid(uuid_bytes)=="GPU-12345678-90ab-cdef-0123-456789abcdef");
    KFD_CHECK(cuda_gpu_uuid(no_uuid).empty()&&cuda_gpu_uuid(nullptr).empty());
    constexpr uint32_t types[]{kGgmlQ4_0,kGgmlQ8_0,kGgmlQ4K,kGgmlQ5K,kGgmlQ6K,kGgmlIq3Xxs,kGgmlIq3S,255};
    for(int m=0;m<=65;++m)for(auto g:types)for(auto u:types) {
        const bool pair=(g==kGgmlQ4_0||g==kGgmlQ8_0)&&(u==kGgmlQ4_0||u==kGgmlQ8_0);
        KFD_CHECK(ampere_block32_m1_share_eligible(m,g,u)==(pair&&m==1));
        KFD_CHECK(ampere_block32_mma_share_eligible(m,g,u)==(pair&&m>16&&m<=32));
    }
    for(int sub=0;sub<8;++sub)for(int half=0;half<2;++half)for(int k4=0;k4<4;++k4)
     for(int i=0;i<4;++i) {
        const int k=Block32Fragment::column(sub,half,k4,i);
        KFD_CHECK(k==sub*32+half*16+k4*2+(i>=2?8:0)+(i&1));
    }
    // The paired FMA schedule consumes the exact same k sequence per
    // projection and never replaces two FMAs with a different rounding.
    for(int seed=0;seed<64;++seed)for(int k4=0;k4<4;++k4) {
        float a=0,b=0,pa=0,pb=0;
        auto w=[](int k,int seed){return float((k*17+seed*31)%255-127)/512.0f;};
        auto x=[](int k){return float((k*19)%97-48)/128.0f;};
        for(int sub=0;sub<8;++sub)for(int h=0;h<2;++h)for(int i=0;i<4;++i) {
            const int k=Block32Fragment::column(sub,h,k4,i);
            a=std::fma(w(k,seed),x(k),a);
        }
        for(int sub=0;sub<8;++sub)for(int h=0;h<2;++h)for(int i=0;i<4;++i) {
            const int k=Block32Fragment::column(sub,h,k4,i);
            b=std::fma(w(k,seed+13),x(k),b);
            const float xk=x(k);
            pa=std::fma(w(k,seed),xk,pa);pb=std::fma(w(k,seed+13),xk,pb);
        }
        KFD_CHECK(std::bit_cast<uint32_t>(a)==std::bit_cast<uint32_t>(pa));
        KFD_CHECK(std::bit_cast<uint32_t>(b)==std::bit_cast<uint32_t>(pb));
    }
    AmpereExecutionReceipt capture(true),out(true);
    capture.note_block32_m1(true,true);capture.note_block32_mma(true,true);
    out.add_if_complete(capture,false);
    KFD_CHECK(out.block32_m1_eligible==0 && out.block32_mma_eligible==0);
    out.add_if_complete(capture,true);
    out.note_block32_m1(true,false);out.note_block32_mma(true,false);
    KFD_CHECK(out.block32_m1_eligible==2 && out.block32_m1_selected==1);
    KFD_CHECK(out.block32_mma_eligible==2 && out.block32_mma_selected==1);
}

static void test_cuda_q4_0_tile8_contract() {
    using namespace cuda_ffn;
    KFD_CHECK(kGgmlQ4_0==2 && raw_block_bytes(kGgmlQ4_0)==144);
    KFD_CHECK(!is_supported_quant(kGgmlQ4_0) && !is_supported_quant(kGgmlQ4_0,true));
    KFD_CHECK(is_supported_quant(kGgmlQ4_0,false,true));
    KFD_CHECK(!is_supported_quant(kGgmlQ8_0,false,true));
    KFD_CHECK(!is_supported_quant(255,true,true));
    KFD_CHECK(ffn_quant::matrix_bytes(kGgmlQ4_0,256,512)==256u*288u);
    KFD_CHECK(!ffn_quant::matrix_bytes(kGgmlQ4_0,256,32));
    KFD_CHECK(!ampere_fuse_q6_gu(true,kGgmlQ6K,kGgmlQ4_0));
    KFD_CHECK(ampere_needs_generic_gu(true,1,kGgmlQ6K,kGgmlQ4_0,true));
    for(auto g:{kGgmlQ4_0,kGgmlQ8_0})for(auto u:{kGgmlQ4_0,kGgmlQ8_0})
        KFD_CHECK(!ampere_needs_generic_gu(false,1,g,u,false));

    std::array<uint8_t,Q4Tile8::tile_bytes> raw{},tile{},roundtrip{};
    std::array<unsigned,Q4Tile8::tile_bytes> rs{},ts{};
    for(size_t i=0;i<raw.size();++i)raw[i]=static_cast<uint8_t>(i*71+(i>>3));
    auto move=[&](size_t a,size_t b) {
        KFD_CHECK(a<raw.size()&&b<tile.size());++rs[a];++ts[b];
        tile[b]=raw[a];roundtrip[a]=tile[b];
    };
    for(int s=0;s<8;++s) for(int lane=0;lane<32;++lane) {
        const int row=lane/4,k4=lane%4;
        if(k4==0)for(int i=0;i<2;++i)
            move(Q4Tile8::raw_offset(row,1,0,s)+i,Q4Tile8::scale_offset(s,row)+i);
        uint32_t word=0;
        for(int i=0;i<4;++i) {
            const int k=Q4Tile8::code_index(k4,i);
            KFD_CHECK(k==k4*2+(i>=2?8:0)+(i&1));
            move(Q4Tile8::raw_offset(row,1,0,s)+2+k,Q4Tile8::word_offset(s,lane)+i);
            word|=uint32_t(raw[Q4Tile8::raw_offset(row,1,0,s)+2+k])<<(8*i);
        }
        for(int h=0;h<2;++h)for(int i=0;i<4;++i) {
            const int k=Q4Tile8::code_index(k4,i);
            const int q=(raw[Q4Tile8::raw_offset(row,1,0,s)+2+k]>>(h*4))&15;
            KFD_CHECK(Q4Tile8::signed_code(word,h,i)==q-8);
        }
    }
    KFD_CHECK(raw==roundtrip);
    for(size_t i=0;i<raw.size();++i)KFD_CHECK(rs[i]==1&&ts[i]==1);
    for(int r=0;r<32;++r)for(int kb=0;kb<3;++kb)for(int s=0;s<8;++s)
        KFD_CHECK(Q4Tile8::raw_offset(r,3,kb,s)==(size_t(r)*24+kb*8+s)*18);
    for(unsigned byte=0;byte<256;++byte)for(int h=0;h<2;++h)for(int i=0;i<4;++i)
        KFD_CHECK(Q4Tile8::signed_code(byte<<(8*i),h,i)==int((byte>>(4*h))&15)-8);
    constexpr uint64_t dims[]{512,256};
    KFD_CHECK(hetero::valid_split_weight(dims,256u*288u,kGgmlQ4_0,256,512));
    KFD_CHECK(!hetero::valid_split_weight(dims,256u*288u-1,kGgmlQ4_0,256,512));
}

static void test_cuda_q8_tile8_contract() {
    using namespace cuda_ffn;
    // Admission is separate from wire geometry. Existing five formats are
    // unchanged, Q8 requires explicit capability and unknown remains closed.
    KFD_CHECK(raw_block_bytes(kGgmlQ8_0)==272);
    KFD_CHECK(!is_supported_quant(kGgmlQ8_0) && is_supported_quant(kGgmlQ8_0,true));
    KFD_CHECK(!is_supported_quant(255,true));
    KFD_CHECK(ffn_quant::matrix_bytes(kGgmlQ8_0,64,512)==64u*544u);
    KFD_CHECK(!ffn_quant::matrix_bytes(kGgmlQ8_0,64,32));
    KFD_CHECK(!ampere_fuse_q6_gu(true,kGgmlQ6K,kGgmlQ8_0));
    KFD_CHECK(ampere_needs_generic_gu(true,1,kGgmlQ6K,kGgmlQ8_0,true));
    KFD_CHECK(!ampere_needs_generic_gu(false,1,kGgmlQ8_0,kGgmlQ8_0,false));
    // Every raw byte has exactly one tile destination, and each coalesced
    // lane word corresponds to the expected signed weight fragment.
    std::array<uint8_t,Q8Tile8::tile_bytes> raw{},tile{},from_tile{};
    std::array<unsigned,Q8Tile8::tile_bytes> src_seen{},dst_seen{};
    for(unsigned i=0;i<raw.size();++i)raw[i]=static_cast<uint8_t>(i*71+(i>>3));
    auto move=[&](size_t a,size_t b) {
        KFD_CHECK(a<raw.size()&&b<tile.size()); ++src_seen[a]; ++dst_seen[b];
        tile[b]=raw[a];from_tile[a]=tile[b];
    };
    for(int s=0;s<8;++s)for(int lane=0;lane<32;++lane) {
        const int row=lane/4,k4=lane%4;
        if(k4==0)for(int i=0;i<2;++i)
            move(Q8Tile8::raw_offset(row,1,0,s)+i,Q8Tile8::scale_offset(s,row)+i);
        for(int h=0;h<2;++h)for(int i=0;i<4;++i) {
            const int k=Q8Tile8::code_index(h,k4,i);
            KFD_CHECK(k==h*16+k4*2+(i>1?8:0)+(i&1));
            move(Q8Tile8::raw_offset(row,1,0,s)+2+k,Q8Tile8::word_offset(s,h,lane)+i);
        }
    }
    KFD_CHECK(raw==from_tile);
    for(unsigned i=0;i<raw.size();++i) KFD_CHECK(src_seen[i]==1&&dst_seen[i]==1);
    // Verify larger raw matrix addressing and exact tile row-group offsets.
    for(int r=0;r<32;++r)for(int kb=0;kb<3;++kb)for(int s=0;s<8;++s)
        KFD_CHECK(Q8Tile8::raw_offset(r,3,kb,s)==(size_t(r)*24+kb*8+s)*34);
    for(int bits=0;bits<65536;++bits)
        KFD_CHECK(Q8Tile8::finite_scale(uint16_t(bits))==((bits&0x7c00)!=0x7c00));
    // Matrix slicing uses the exact wire size; the 32-element wire
    // physical block is regrouped into 256-element execution blocks.
    constexpr uint64_t dims[]{512,256};
    KFD_CHECK(hetero::valid_split_weight(dims,256u*544u,kGgmlQ8_0,256,512));
    KFD_CHECK(!hetero::valid_split_weight(dims,256u*544u-1,kGgmlQ8_0,256,512));
}

static void test_ampere_tail48_contract() {
    using namespace cuda_ffn;
    for(int m=1;m<=128;++m) {
        const int expected=m<=16?1:m<=32?2:4;
        KFD_CHECK(ampere_m_tiles(m,false)==expected);
        KFD_CHECK(ampere_m_tiles(m,true)==(m>=33&&m<=48?3:expected));
    }
    // 48-row CTA covers each live row once, same owner/accum order as MT4,
    // and does no work for tile 3. M1 remains its scalar special case.
    for(int m=33;m<=48;++m) {
        int writes[64][32]{};
        for(int t=0;t<128;++t)for(int mt=0;mt<3;++mt)for(int half=0;half<2;++half) {
            const int r=MmaOutput::row(t,mt,half),c=MmaOutput::column(t);
            if(r<m){++writes[r][c];++writes[r][c+1];}
        }
        for(int r=0;r<64;++r)for(int c=0;c<32;++c)KFD_CHECK(writes[r][c]==(r<m?1:0));
    }
}

static void test_ampere_dual_shape_graph() {
    using namespace cuda_ffn;
    for(int rows=0;rows<=64;++rows) for(bool enabled:{false,true}) {
        KFD_CHECK(I8ReplayShape::secondary_rows(rows,enabled)==(enabled&&rows>1?1:0));
    }
    const I8ReplayShape primary{16,true,true}, secondary{1,false,false};
    for(int rows=1;rows<=64;++rows) for(bool fp16:{false,true})
     for(bool keep:{false,true}) for(bool profile:{false,true})
      for(bool direct:{false,true}) for(bool ready:{false,true}) {
        const bool eligible=rows==1&&!fp16&&!keep&&!profile&&!direct;
        KFD_CHECK(I8ReplayShape::secondary_eligible(primary,secondary,rows,fp16,keep,profile,direct)==eligible);
        const auto chosen=I8ReplayShape::select(primary,true,secondary,ready,rows,fp16,keep,profile,direct);
        const int expected=direct||profile?-1:rows==16&&fp16&&keep?0:eligible&&ready?1:-1;
        KFD_CHECK(chosen==expected);
    }
    KFD_CHECK(!I8ReplayShape::secondary_eligible({1,false,false},secondary,1,false,false,false,false));
    KFD_CHECK(!I8ReplayShape::secondary_eligible({},secondary,1,false,false,false,false));
    AmpereExecutionReceipt capture(true),process(true);
    capture.note_graph(true,true);
    process.add_if_complete(capture,false);
    KFD_CHECK(process.graph_selected==0 && process.graph_eligible==0);
    process.add_if_complete(capture,true);
    process.note_graph(true,false);
    KFD_CHECK(process.graph_selected==1 && process.graph_eligible==2);
}

static void test_ampere_execution_receipt() {
    using namespace cuda_ffn;
    AmpereExecutionReceipt disabled(false),captured(true),process(true);
    disabled.note_mixed(true,true);disabled.note_cp(true,true);
    KFD_CHECK(disabled.mixed_eligible==0 && disabled.cp_eligible==0);
    captured.note_mixed(true,true);captured.note_mixed(true,false);captured.note_mixed(false,false);
    captured.note_cp(true,true);captured.note_cp(true,false);captured.note_cp(true,true);
    captured.note_q6(true,true);captured.note_q6(true,false);captured.note_q6(false,false);
    // Merely recording a CUDA Graph did not commit an execution.
    KFD_CHECK(process.mixed_eligible==0 && process.cp_eligible==0);
    process.add_if_complete(captured,false);
    KFD_CHECK(process.mixed_eligible==0 && process.cp_eligible==0);
    process.add_if_complete(captured,true);process.add_if_complete(captured,true);
    KFD_CHECK(process.mixed_eligible==4 && process.mixed_selected==2);
    KFD_CHECK(process.cp_eligible==6 && process.cp_selected==4);
    KFD_CHECK(process.q6_eligible==4 && process.q6_selected==2);
    AmpereExecutionReceipt direct(true);
    direct.note_cp(true,false);direct.note_mixed(true,false);
    process.add_if_complete(direct,true);
    KFD_CHECK(process.cp_eligible==7 && process.cp_selected==4 && process.mixed_eligible==5 && process.mixed_selected==2);
}

static void test_ampere_q6_fused_contract() {
    using namespace cuda_ffn;
    constexpr uint32_t types[]{kGgmlIq3Xxs,kGgmlIq3S,kGgmlQ4K,kGgmlQ5K,kGgmlQ6K};
    for(unsigned g=0;g<5;++g) for(unsigned u=0;u<5;++u) for(bool enabled:{false,true}) {
        const bool expected=enabled && g>=2 && u>=2 && (g==4 || u==4);
        KFD_CHECK(ampere_fuse_q6_gu(enabled,types[g],types[u])==expected);
        for(int rows=1;rows<=64;++rows) for(bool mixed:{false,true}) {
            KFD_CHECK(ampere_needs_generic_gu(mixed,rows,types[g],types[u],enabled)==
                (ampere_needs_generic_gu(mixed,rows,types[g],types[u])&&!expected));
        }
    }
    KFD_CHECK(!ampere_fuse_q6_gu(true,255,kGgmlQ6K));
    // Eight-warp MT4 shared X and output ownership: four warps per
    // projection, each logical element published once before epilogue.
    int writes[2][4][16][32]{},reads[4][16][32]{},xstage[16][32]{};
    for(int tid=0;tid<256;++tid) {
        const int proj=tid/128,local=tid%128,warp=tid/32,lane=tid%32;
        for(int it=0;it<2;++it) {
            const int idx=tid+it*256,r=idx/32,c=idx%32;
            ++xstage[r][c^(r&7)];
        }
        for(int mt=0;mt<4;++mt) for(int half=0;half<2;++half) {
            const int r=MmaOutput::row(local,mt,half)&15,c=MmaOutput::column(local);
            ++writes[proj][mt][r][c];++writes[proj][mt][r][c+1];
            ++reads[mt][warp+half*8][lane];
        }
    }
    for(auto& proj:writes)for(auto& mt:proj)for(auto& row:mt)for(auto count:row)KFD_CHECK(count==1);
    for(auto& mt:reads)for(auto& row:mt)for(auto count:row)KFD_CHECK(count==1);
    for(auto& row:xstage)for(auto count:row)KFD_CHECK(count==1);

    // Per-projection FMA association is preserved when the two independent
    // accumulators are interleaved over K tiles. Model the exact ordering
    // and final SiLU product for multiple tile extents.
    uint32_t rng=0xe652c0u; // deterministic below; only finite values
    auto draw=[&](){rng=rng*1664525u+1013904223u;return float(int(rng%257)-128)/64.0f;};
    for(int blocks:{1,8,16,32}) for(int trial=0;trial<128;++trial) {
        std::vector<float> x(blocks*256),g(blocks*256),u(blocks*256);
        for(size_t i=0;i<x.size();++i){x[i]=draw();g[i]=draw();u[i]=draw();}
        float sep_g=0,sep_u=0,fused_g=0,fused_u=0;
        for(size_t i=0;i<x.size();++i)sep_g=std::fma(g[i],x[i],sep_g);
        for(size_t i=0;i<x.size();++i)sep_u=std::fma(u[i],x[i],sep_u);
        for(int b=0;b<blocks;++b) {
            for(int j=0;j<256;++j){const auto i=b*256+j;fused_g=std::fma(g[i],x[i],fused_g);}
            for(int j=0;j<256;++j){const auto i=b*256+j;fused_u=std::fma(u[i],x[i],fused_u);}
        }
        KFD_CHECK(std::memcmp(&sep_g,&fused_g,4)==0 && std::memcmp(&sep_u,&fused_u,4)==0);
    }
}

static void test_ampere_stage_contract() {
    using namespace cuda_ffn;
    KFD_CHECK(!ampere_opt_in(nullptr) && !ampere_opt_in("0") && !ampere_opt_in("10"));
    KFD_CHECK(ampere_opt_in("1"));
    for (int M=1; M<=16; ++M) {
        int visited[16][32]{};
        for (int tid=0; tid<128; ++tid) for (int it=0; it<4; ++it) {
            const AmpereStageAddress a(tid,it);
            KFD_CHECK(a.row<16 && a.column<32 && a.shared_column<32);
            KFD_CHECK(a.live_bytes(M)==(a.row<M ? 16 : 0));
            KFD_CHECK((a.shared_column^(a.row&7))==a.column);
            ++visited[a.row][a.shared_column];
        }
        for (auto& row:visited) for (auto c:row) KFD_CHECK(c==1);
    }
    for (int blocks=1; blocks<=128; ++blocks) {
        int occupied[2]{0,-1};
        for (int k=0; k<blocks; ++k) {
            const auto st=AmperePingPong(k,blocks);
            KFD_CHECK(occupied[st.current]==k);
            if (st.has_next) { KFD_CHECK(st.next!=st.current); occupied[st.next]=k+1; }
        }
    }
    KFD_CHECK(!ampere_fuse_mixed_m1(false,1,kGgmlQ4K,kGgmlQ5K));
    KFD_CHECK(!ampere_fuse_mixed_m1(true,2,kGgmlQ4K,kGgmlQ5K));
    KFD_CHECK(!ampere_fuse_mixed_m1(true,1,kGgmlIq3S,kGgmlQ5K));
    KFD_CHECK(ampere_fuse_mixed_m1(true,1,kGgmlQ4K,kGgmlQ5K));
    KFD_CHECK(ampere_fuse_mixed_m1(true,1,kGgmlQ5K,kGgmlQ4K));
    KFD_CHECK(ampere_fuse_mixed_m1(true,1,kGgmlQ5K,kGgmlQ5K));
    constexpr uint32_t types[]{kGgmlIq3Xxs,kGgmlIq3S,kGgmlQ4K,kGgmlQ5K,kGgmlQ6K};
    for (bool opt : {false,true}) for (unsigned g=0; g<5; ++g) for (unsigned u=0; u<5; ++u) {
        bool any_generic=false;
        for (int rows=1; rows<=64; ++rows) {
            const bool expected = !((g<2 && u<2) ||
                (g>=2 && g<=3 && u>=2 && u<=3 && (rows>1 || (g==2 && u==2) || opt)));
            KFD_CHECK(ampere_needs_generic_gu(opt,rows,types[g],types[u])==expected);
            any_generic|=expected;
        }
        KFD_CHECK(ampere_needs_generic_gu(opt,1,types[g],types[u])==any_generic);
    }
    KFD_CHECK(ampere_needs_generic_gu(true,1,255,kGgmlQ4K));
    for (uint32_t m : {1u,16u,32u,64u}) for (uint32_t w : {256u,2048u,6656u,131072u}) {
        const hetero::CudaFfnIntermediateLayout a{m,w};
        const auto elements=uint64_t{m}*w;
        KFD_CHECK(a.i8_bytes()==elements && a.scales_bytes()==elements/8 && a.fp16_bytes()==2*elements);
        KFD_CHECK(a.compact_bytes()==2*elements && a.i8_bytes()%alignof(float)==0);
        KFD_CHECK(a.total_bytes(false,false)==elements*(3+8)+elements/8);
        KFD_CHECK(a.total_bytes(true,false)==2*elements);
        KFD_CHECK(a.total_bytes(true,true)==10*elements);
        const hetero::HeteroExecutionShape old{4096,52,m};
        const hetero::HeteroExecutionShape shared{4096,52,m,true,false};
        const hetero::HeteroExecutionShape shared_gu{4096,52,m,true,true};
        KFD_CHECK(old.cuda_scratch_bytes(w)-shared.cuda_scratch_bytes(w)==9*elements+elements/8);
        KFD_CHECK(old.cuda_scratch_bytes(w)-shared_gu.cuda_scratch_bytes(w)==elements+elements/8);
        KFD_CHECK(old.cuda_host_bytes()==shared.cuda_host_bytes());
        KFD_CHECK(shared.cuda_reserve(w)>=384ull*1024*1024);
    }

}
static void test_cuda_ple_compact() {
    using namespace strata::ngram;
    constexpr size_t n = 128;
    uint32_t ids[n]{}, selected[n]{}, positions[n]{}, output[n]{};
    for (uint32_t limit=0; limit<=66; ++limit) {
        for (size_t i=0; i<n; ++i) { ids[i]=static_cast<uint32_t>((i*37)%67); output[i]=UINT32_MAX; }
        const auto count=compact_cuda_ple_rows(ids,n,limit,selected,positions);
        size_t expect=0;
        for (size_t i=0; i<n; ++i) if (ids[i]<limit) {
            KFD_CHECK(selected[expect]==ids[i] && positions[expect]==i);
            ++expect;
        }
        KFD_CHECK(count==expect);
        scatter_cuda_ple_runs(positions,count,[&](size_t src,size_t dst,size_t len) {
            for (size_t j=0;j<len;++j) output[dst+j]=selected[src+j];
        });
        for (size_t i=0;i<n;++i) KFD_CHECK(output[i]==(ids[i]<limit?ids[i]:UINT32_MAX));
    }
    uint8_t zero[90]{};
    cuda_ple_zero_raw(zero,90,STRATA_PLE_CUDA_FMT_IQ4_NL);
    for (size_t i=0;i<90;++i) KFD_CHECK(zero[i]==(i%18<2?0:0x88));
    cuda_ple_zero_raw(zero,90,STRATA_PLE_CUDA_FMT_Q8_0);
    for (auto b:zero) KFD_CHECK(b==0);
}

static void test_df2_execution_bounds() {
    using namespace strata::core;
    KFD_CHECK(df2_cuda_draft_span_valid(0,1,1));
    KFD_CHECK(df2_cuda_draft_span_valid(INT32_MAX-8,1,1));
    KFD_CHECK(!df2_cuda_draft_span_valid(INT32_MAX-7,1,1));
    KFD_CHECK(df2_cuda_draft_span_valid(INT32_MAX-71,8,8));
    KFD_CHECK(!df2_cuda_draft_span_valid(INT32_MAX-70,8,8));
    KFD_CHECK(!df2_cuda_draft_span_valid(INT64_MAX,8,INT32_MAX));
    KFD_CHECK(!df2_cuda_draft_span_valid(-1,8,1));
    KFD_CHECK(!df2_cuda_draft_span_valid(0,0,1));
    KFD_CHECK(!df2_cuda_draft_span_valid(0,8,0));
    KFD_CHECK(!df2_cuda_draft_span_valid(0,9,1));
    KFD_CHECK(!df2_cuda_draft_span_valid(0,8,INT32_MAX));
    KFD_CHECK(df2_cuda_epoch_next(1)==2);
    KFD_CHECK(df2_cuda_epoch_next(INT32_MAX-1)==INT32_MAX);
    KFD_CHECK(df2_cuda_epoch_next(INT32_MAX)==1);
    KFD_CHECK(df2_cuda_epoch_next(0)==1);
    KFD_CHECK(!df2_cuda_anchor_valid(-1,100));
    KFD_CHECK(!df2_cuda_anchor_valid(100,100));
    KFD_CHECK(df2_cuda_anchor_valid(99,100));
}

static void test_df2_cuda_pack_index() {
    using namespace strata::core;
    Df2CudaPackIndex dst;
    std::string err;
    const std::string valid="cfg hidden 2048\ncfg layers 5\ncfg rope_theta 1e7\ncfg eps 1e-6\n"
        "cfg block 8\ncfg conv_kernel 2\ncfg taps 19,23,27,31,35\ncfg source future_model_v2\n"
        "cfg other future\nt fc.weight q4_0 2048 10240 0 11796480\nend\n     ";
    KFD_CHECK(parse_df2_cuda_pack_index(valid,dst,err));
    KFD_CHECK(dst.N==2048 && dst.L==5 && dst.theta==1e7f && dst.taps.size()==5);
    KFD_CHECK(dst.tensors.size()==1 && dst.total_blob==11796480 && dst.source=="future_model_v2");
    const std::vector<std::string> bad={
        "cfg hidden 2048xyz\nend\n",
        "cfg hidden 999999999999999999999999\nend\n",
        "cfg rope_theta nan\nend\n", "cfg eps 1e-999\nend\n",
        "cfg hidden 2048\ncfg hidden 2560\nend\n",
        "cfg taps 19,,23\nend\n", "cfg taps 19,\nend\n",
        "cfg taps -1,23\nend\n", "cfg taps 19junk\nend\n",
        "cfg block 4\nend\n", "cfg conv_kernel 3\nend\n",
        "t a q4_0 1 1 18446744073709551615 1\nend\n",
        "t a q4_0 999999999999999999999999 1 0 1\nend\n",
        "t a q4_0 1 1 -1 1\nend\n", "t a q4_0 1 1 0 0\nend\n",
        "t a q4_0 1 1 0 1 extra\nend\n", "t a q4_0 1 1 0 1\n",
        "t a q4_0 1 1 0 1\nt a q4_0 1 1 16 1\nend\n",
        "end\nt a q4_0 1 1 0 1\n", "cfg hidden 2048\nunknown\nend\n"
    };
    for(auto x:bad) {
        if(x.rfind("cfg ",0)==0 && x.find("\nt ")==std::string::npos)
            x.insert(x.rfind("end"),"t a q4_0 1 1 0 16\n");
        KFD_CHECK(!parse_df2_cuda_pack_index(x,dst,err));
        KFD_CHECK(!err.empty() && dst.N==2048 && dst.total_blob==11796480);
    }
    KFD_CHECK(!parse_df2_cuda_pack_index(std::string("cfg hidden 2048\0junk\nend\n",25),dst,err));
    KFD_CHECK(parse_df2_cuda_pack_index("cfg taps 0,1\r\nt a q8_0 1 32 0 34\r\nend\r\n",dst,err));
    KFD_CHECK(dst.taps.size()==2 && dst.total_blob==34);
    KFD_CHECK(parse_df2_cuda_pack_index("cfg tap_kind layer_input\nt a q8_0 1 32 0 34\nend\n",dst,err));
    KFD_CHECK(dst.tap=="block-input");
    KFD_CHECK(!parse_df2_cuda_pack_index("cfg tap output\ncfg tap_kind layer_input\nt a q8_0 1 32 0 34\nend\n",dst,err));
    KFD_CHECK(!parse_df2_cuda_pack_index("cfg tap_kind future_unknown\nt a q8_0 1 32 0 34\nend\n",dst,err));
    KFD_CHECK(!parse_df2_cuda_pack_index("t a q8_0 1 32 0 34\nt b f32 1 1 32 4\nend\n",dst,err));
    KFD_CHECK(!parse_df2_cuda_pack_index("t a q8_0 1 32 1 34\nend\n",dst,err));
    KFD_CHECK(df2_cuda_device_ordinal_admitted(1,2) && !df2_cuda_device_ordinal_admitted(2,2));
    KFD_CHECK(!df2_cuda_device_ordinal_admitted(-1,2) && !df2_cuda_device_ordinal_admitted(0,0));
}

static void test_df2_cuda_head_stage_contract() {
    using namespace strata::core;
    const auto plain=Df2CudaHeadWorkspace::make(95000,false,false);
    KFD_CHECK(plain.logits_elems==7*95000 && plain.topk_words==7*64*16*2);
    KFD_CHECK(plain.screen_elems==0 && plain.stage_rows==0);
    const auto screened=Df2CudaHeadWorkspace::make(95000,true,true);
    KFD_CHECK(screened.logits_elems==0 && screened.topk_words==0);
    KFD_CHECK(screened.screen_elems==95000*32 && screened.stage_rows==4096);
    KFD_CHECK(!Df2CudaHeadWorkspace::make(0,true,true).valid());
    KFD_CHECK(!Df2CudaHeadWorkspace::make(int64_t(INT32_MAX)+1,true,true).valid());
    for(int rows:{1,4095,4096,4097,95000,248320}) {
        const auto all=Df2CudaHeadWorkspace::make(rows,true,false);
        const auto chunk=Df2CudaHeadWorkspace::make(rows,true,true);
        KFD_CHECK(all.stage_rows==size_t(rows) && chunk.stage_rows<=4096);
        size_t offset=0;
        for(size_t first=0;first<size_t(rows);) {
            const auto part=chunk.stage(first);
            KFD_CHECK(part.rows>0 && part.rows<=chunk.stage_rows);
            KFD_CHECK(part.element_offset==offset);
            KFD_CHECK(part.elements==part.rows*32);
            offset+=part.elements;
            first+=part.rows;
        }
        KFD_CHECK(offset==all.screen_elems && offset==chunk.screen_elems);
        KFD_CHECK(chunk.stage(size_t(rows)).rows==0);
    }
}

static void test_df2_cuda_pack_contract() {
    using namespace strata::core;
    const auto qwen = Df2CudaPackGeometry::make(2048,16,2,128,6144,16,5,2048,248320);
    const auto flash = Df2CudaPackGeometry::make(2560,32,8,128,10240,16,5,2048,200000);
    KFD_CHECK(qwen.valid() && qwen.tap_width==10240 && qwen.dyn_width==512);
    KFD_CHECK(qwen.block_quant_width==6144 && qwen.context_quant_width==10240);
    KFD_CHECK(flash.valid() && flash.q_width==4096 && flash.kv_width==1024 && flash.dyn_width==640);
    KFD_CHECK(flash.block_quant_width==10240 && flash.context_quant_width==12800);
    const auto wide= Df2CudaPackGeometry::make(2048,16,2,128,16384,8,16,2048,248320);
    KFD_CHECK(wide.valid() && wide.tap_width==32768 && wide.dyn_width==1024);
    KFD_CHECK(wide.block_quant_width==16384 && wide.context_quant_width==32768);
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,0,16,5,2048,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,6145,16,5,2048,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,6144,0,5,2048,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,6144,16,17,2048,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,6144,16,5,2049,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,6144,16,5,0,248320).valid());
    KFD_CHECK(!Df2CudaPackGeometry::make(2048,16,2,128,INT32_MAX,16,5,2048,248320).valid());
    KFD_CHECK(df2_cuda_pack_matrix("q4_0", 256,2048,256*2048/32*18,256,2048));
    KFD_CHECK(df2_cuda_pack_matrix("q8_0", 256,2048,256*2048/32*34,256,2048));
    KFD_CHECK(!df2_cuda_pack_matrix("q8_0", 256,2048,256*2048/32*34-1,256,2048));
    KFD_CHECK(!df2_cuda_pack_matrix("q8_0", 256,1024,256*1024/32*34,256,2048));
    KFD_CHECK(!df2_cuda_pack_matrix("bf16", 256,2048,256*2048*2,256,2048));
    KFD_CHECK(df2_cuda_pack_f32("f32", 128,1,512,128));
    KFD_CHECK(df2_cuda_pack_f32("f32", 1,128,512,128));
    KFD_CHECK(!df2_cuda_pack_f32("f32", INT64_MAX,2,512,128));
    KFD_CHECK(!df2_cuda_pack_f32("f32", 1,128,511,128));
    KFD_CHECK(df2_cuda_codebook("bf16",248320,256,248320ULL*256*2,248320));
    KFD_CHECK(df2_cuda_codebook("q4_0",248320,256,248320ULL*8*18,248320));
    KFD_CHECK(!df2_cuda_codebook("q8_0",248320,256,248320ULL*8*34,248320));
    KFD_CHECK(!df2_cuda_codebook("bf16",100,256,100*256*2,101));
    KFD_CHECK(!df2_cuda_codebook("bf16",INT64_MAX,256,0,100));
    // Every retained window key survives eight ahead-of-commit writes.
    for (int64_t pos=2048;pos<2176;++pos) {
        std::array<int64_t,kDf2CudaRingSlots> tags{};
        for(int64_t i=pos-kDf2CudaWindowRows;i<pos;++i) tags[i%kDf2CudaRingSlots]=i;
        for(int ahead=0;ahead<16;++ahead) tags[(pos+ahead)%kDf2CudaRingSlots]=pos+ahead;
        for(int64_t i=pos-kDf2CudaWindowRows;i<pos;++i)
            KFD_CHECK(tags[i%kDf2CudaRingSlots]==i);
    }
}

static void test_df2_relay_packet() {
    using strata::core::Df2RelayPacket;
    constexpr auto p = Df2RelayPacket::compute(2048,5,8);
    static_assert(p.anchor_offset==128 && p.taps_offset==8320 && p.row_bytes==40960);
    static_assert(p.live_bytes(1)==49280 && p.live_bytes(8)==p.capacity);
    static_assert(!p.live_bytes(0) && !p.live_bytes(9));
    static_assert(!Df2RelayPacket::compute(SIZE_MAX,5,8).capacity);
    for (size_t hidden: {128u,2048u,4096u,6656u})
        for (size_t taps=1;taps<=16;++taps) {
            const auto shape=Df2RelayPacket::compute(hidden,taps,8);
            std::vector<uint8_t> host(shape.capacity), gpu(shape.capacity,0xFF);
            for (size_t i=0;i<host.size();++i) host[i]=static_cast<uint8_t>(i*13);
            for (size_t rows=1;rows<=8;++rows) {
                std::fill(gpu.begin(),gpu.end(),0xFF);
                std::memcpy(gpu.data(),host.data(),shape.live_bytes(rows));
                KFD_CHECK(std::memcmp(gpu.data()+shape.anchor_offset,host.data()+shape.anchor_offset,hidden*4)==0);
                KFD_CHECK(std::memcmp(gpu.data()+shape.taps_offset,host.data()+shape.taps_offset,rows*shape.row_bytes)==0);
                for(size_t i=shape.live_bytes(rows);i<gpu.size();++i) KFD_CHECK(gpu[i]==0xFF);
            }
        }
}

static void test_cuda_ple_dedup() {
    using namespace strata::ngram;
    constexpr size_t n=4096;
    CudaPleUniquePlan<n> plan{};
    std::vector<uint32_t> ids(n),selected(n),positions(n),output(n),reference(n);
    uint32_t rng=3;
    for (size_t count : {size_t(1),16ul,96ul,127ul,4096ul})
        for (int trial=0;trial<64;++trial) {
            const uint64_t total=trial==1?uint64_t{UINT32_MAX}+1:110;
            const uint64_t resident=trial==2?0:55;
            for (size_t i=0;i<count;++i) {
                rng=rng*1664525u+1013904223u;
                ids[i]=trial==0?7u:trial==1?UINT32_MAX:trial==3?(uint32_t)i:rng%128;
                reference[i]=ids[i]>=total?0:ids[i]+1;
                output[i]=0xdeadbeef;
            }
            const auto sends=plan.build(ids.data(),count,resident,total,selected.data(),positions.data());
            size_t expect=0;
            for(size_t i=0;i<count;++i) {
                size_t first=i;
                for(size_t j=0;j<i;++j) if(reference[j]==reference[i]) {first=j;break;}
                KFD_CHECK(plan.first[i]==first);
                if (first==i && ids[i]<resident) {
                    KFD_CHECK(selected[expect]==ids[i] && positions[expect]==i);
                    ++expect;
                }
                if (first==i && ids[i]>=resident) output[i]=reference[i];
            }
            KFD_CHECK(expect==sends);
            scatter_cuda_ple_runs(positions.data(),sends,[&](size_t src,size_t dst,size_t len) {
                for(size_t j=0;j<len;++j) output[dst+j]=selected[src+j]+1;
            });
            plan.scatter_duplicates(count,[&](size_t src,size_t dst,size_t len) {
                std::memcpy(output.data()+dst,output.data()+src,len*sizeof(uint32_t));
            });
            KFD_CHECK(std::equal(output.begin(),output.begin()+count,reference.begin()));
        }
}

static void test_df2_context_pipeline() {
    using strata::kernels::Df2ContextSlot;
    for (int n=1;n<=32;++n) {
        int host_owner[2]{-1,-1},dev_owner[2]{-1,-1};
        // A tiny event-DAG simulation: enqueue DMA after old consume,
        // and consume after this tile's DMA. The slot identities never collide.
        for(int t=0;t<n;++t) {
            const Df2ContextSlot s(t);
            KFD_CHECK(s.slot==(t%2) && s.reused==(t>=2));
            if(s.reused) {
                KFD_CHECK(host_owner[s.slot]==t-2 && dev_owner[s.slot]==t-2);
            } else {
                KFD_CHECK(host_owner[s.slot]==-1 && dev_owner[s.slot]==-1);
            }
            host_owner[s.slot]=t; dev_owner[s.slot]=t;
        }
    }
}
static void test_cuda_lm_upload_layout() {
    using namespace hetero;
    constexpr uint64_t MiB=1ull<<20;
    const auto old=CudaLmUploadLayout::make(70720,3360,false);
    const auto pipe=CudaLmUploadLayout::make(70720,3360,true);
    KFD_CHECK(old.slot_bytes==4096ull*3360 && old.slots==1);
    KFD_CHECK(pipe.slot_bytes<=4*MiB && pipe.slot_bytes%(8*3360)==0 && pipe.slots==2);
    KFD_CHECK(pipe.device_bytes()<old.device_bytes() && pipe.host_bytes()<old.host_bytes());
    for(uint32_t v:{32u,128u,8192u,70720u,248320u}) for(uint64_t row:{210u,840u,3360u,6720u}) {
        for(bool piped:{false,true}) {
            const auto layout=CudaLmUploadLayout::make(v,row,piped);
            KFD_CHECK(layout.valid() && layout.slot_bytes%(8*row)==0);
            if(piped) KFD_CHECK(layout.slot_bytes<=4*MiB);
            const auto shape=HeteroExecutionShape{4096,52,64,false,true,piped};
            KFD_CHECK(shape.lm_host_bytes(v,row)==32ull*(8192+8)+layout.host_bytes());
            KFD_CHECK(shape.lm_device_extra_bytes(v,row)==cuda_lm_live_device_bytes(4096,v)+layout.device_bytes());
            KFD_CHECK(cuda_lm_live_device_bytes(4096,v)==32ull*(8192+8+v/32*8));
            const size_t rows_per=layout.slot_bytes/row;
            size_t done=0;
            for(size_t first=0;first<v;first+=rows_per) {
                const auto n=std::min<size_t>(rows_per,v-first);
                KFD_CHECK(first==done && n%8==0 && n*row<=layout.slot_bytes);
                done+=n;
            }
            KFD_CHECK(done==v);
        }
    }
    KFD_CHECK(!CudaLmUploadLayout::make(31,3360,true).valid());
    KFD_CHECK(!CudaLmUploadLayout::make(32,UINT64_MAX,true).valid());
    const auto wide_tile=CudaLmUploadLayout::make(32,MiB,true);
    KFD_CHECK(wide_tile.valid() && wide_tile.slot_bytes==8*MiB && wide_tile.slots==2);
}

static void test_hetero_cuda_geometry_admission() {
    using namespace hetero;
    constexpr HeteroExecutionShape max_grid{65535u*256,1,1};
    constexpr HeteroExecutionShape bad_grid{65536u*256,1,1};
    constexpr HeteroExecutionShape bad_index{65535u*256,1,256};
    KFD_CHECK(max_grid.valid() && !bad_grid.valid() && !bad_index.valid());
    constexpr HeteroExecutionShape normal{4096,52,256};
    KFD_CHECK(normal.max_nv_blocks()==uint32_t(INT32_MAX)/256/256);
    KFD_CHECK(normal.cuda_reserve(0)==UINT64_MAX);
    KFD_CHECK(normal.cuda_reserve(257)==UINT64_MAX);
    const uint32_t cap=normal.max_nv_blocks()*256;
    KFD_CHECK(normal.cuda_reserve(cap)!=UINT64_MAX);
    KFD_CHECK(normal.cuda_reserve(cap+256)==UINT64_MAX);
    KFD_CHECK(!HeteroSplitPlan::compute(int32_t(cap+2048),normal.max_nv_blocks()+1,false,1ull<<40,
                                       0,UINT64_MAX,UINT64_MAX,true,normal).enabled);
    KFD_CHECK(HeteroSplitPlan::compute(int32_t(cap+2048),normal.max_nv_blocks(),false,1ull<<40,
                                      0,UINT64_MAX,UINT64_MAX,true,normal).enabled);
    KFD_CHECK(!CudaLmUploadLayout::make(32,uint64_t(PTRDIFF_MAX)/32+1,false).valid());
    KFD_CHECK(!CudaLmUploadLayout::make(32,uint64_t(PTRDIFF_MAX)/32+1,true).valid());
    KFD_CHECK((CudaFfnIntermediateLayout{UINT32_MAX,UINT32_MAX}.total_bytes(true,true)==UINT64_MAX));
}

static void test_generic_lm_partition() {
    using namespace hetero;
    constexpr uint64_t MiB=1ull<<20;
    constexpr HeteroExecutionShape shape{4096,52,64};
    constexpr uint64_t ff=8450*MiB, row=3360, amd=15872*MiB,nv=11300*MiB,base=6200*MiB;
    for(int vocab:{32768,65536,131072,202048,248320,320000}) {
        const auto baseline=HeteroSplitPlan::compute(19968,0,false,ff,base+uint64_t(vocab)*row,amd,nv,true,shape);
        auto p=GenericLmPartition::compute(19968,0,0,ff,base,amd,nv,128*MiB,vocab,row,true,shape,baseline);
        KFD_CHECK(p.ffn.enabled && p.amd_rows+p.nv_rows==vocab && p.amd_rows%128==0 && p.nv_rows%32==0);
        KFD_CHECK(p.host_bytes<=128*MiB && p.nv_reserve<=nv);
        const auto exact=HeteroSplitPlan::compute(19968,p.ffn.split_blocks,false,ff,base+uint64_t(p.amd_rows)*row,amd,nv-p.nv_reserve,true,shape);
        KFD_CHECK(exact.enabled && exact.I_nv==p.ffn.I_nv);
        KFD_CHECK(p.estimated_seconds<GenericLmPartition::unsplit_seconds(vocab,row));
    }
    // Explicit split and host budget are both hard constraints.
    auto p=GenericLmPartition::compute(19968,26,131328,ff,base,amd,nv,128*MiB,202048,row,true,shape,{});
    KFD_CHECK(p.ffn.enabled && p.ffn.split_blocks==26 && p.amd_rows==131328);
    KFD_CHECK(!GenericLmPartition::compute(19968,26,131329,ff,base,amd,nv,128*MiB,202048,row,true,shape,{}).ffn.enabled);
    KFD_CHECK(!GenericLmPartition::compute(19968,26,0,ff,base,amd,nv,1,202048,row,true,shape,{}).ffn.enabled);
    KFD_CHECK(!GenericLmPartition::compute(19968,26,0,ff,base,amd,nv,128*MiB,202049,row,true,shape,{}).ffn.enabled);
    KFD_CHECK(!GenericLmPartition::compute(19968,0,0,ff,base,amd,nv,128*MiB,202048,UINT64_MAX,true,shape,{}).ffn.enabled);
    // If both devices have zero feasible split capacity, never claim fit.
    KFD_CHECK(!GenericLmPartition::compute(19968,0,0,ff,base,1*MiB,1*MiB,128*MiB,248320,row,true,shape,{}).ffn.enabled);
    // Exhaustive small-shape oracle: every feasible k/prefix must agree
    // with binary interval admission and the nominal cost choice.
    constexpr HeteroExecutionShape small{1024,28,64};
    constexpr uint64_t small_ff=1024*MiB,small_row=840,small_base=120*MiB;
    constexpr int32_t inter=4096;
    const auto ref=HeteroSplitPlan::compute(inter,0,false,small_ff,0,UINT64_MAX,UINT64_MAX,true,small);
    for(int v:{4096,8192,32768}) for(uint64_t ac:{500*MiB,900*MiB,1500*MiB})
      for(uint64_t nc:{500*MiB,900*MiB,1400*MiB}) for(uint64_t hc:{1*MiB,64*MiB}) {
        const auto base_plan=HeteroSplitPlan::compute(inter,0,false,small_ff,small_base+uint64_t(v)*small_row,ac,nc,true,small);
        const auto got=GenericLmPartition::compute(inter,0,0,small_ff,small_base,ac,nc,hc,v,small_row,true,small,base_plan);
        uint32_t best_distance=UINT32_MAX;double best_time=1e9;
        for(uint32_t k=1;k<=12;++k) for(int a=128;a<=v-32;a+=128) {
            const uint32_t n=v-a;
            const auto reserve=GenericLmPartition::reserve_nv(small,n,small_row);
            const auto delta=GenericLmPartition::distance(k,ref.split_blocks);
            const auto cost=GenericLmPartition::split_seconds(a,n,small_row,small.hidden);
            if (small.lm_host_bytes(n,small_row)>hc || reserve>nc ||
                (base_plan.enabled && (delta>GenericLmPartition::distance(base_plan.split_blocks,ref.split_blocks) ||
                cost>=GenericLmPartition::unsplit_seconds(v,small_row))))continue;
            const auto valid=HeteroSplitPlan::compute(inter,k,false,small_ff,small_base+uint64_t(a)*small_row,ac,nc-reserve,true,small);
            if(valid.enabled&&(delta<best_distance || (delta==best_distance && cost<best_time))) {
                best_distance=delta;best_time=cost;
            }
        }
        KFD_CHECK(got.ffn.enabled==(best_distance!=UINT32_MAX));
        if(got.ffn.enabled) {
            KFD_CHECK(GenericLmPartition::distance(got.ffn.split_blocks,ref.split_blocks)==best_distance);
            KFD_CHECK(got.estimated_seconds==best_time);
        }
      }

    // Native selection: retain the measured route even when a roofline
    // calculation prefers a different k or prefix.
    NativeLmResources b{ff,base,amd,nv,128*MiB,202048*row};
    for(bool joint:{false,true}) {
        const auto m=native_lm_decision(19968,26,false,true,shape,b,202048,131328,true,10*MiB,true,0,joint);
        KFD_CHECK(m.ffn.enabled && m.ffn.split_blocks==26 && m.legacy_geometry && m.amd_rows==131328);
        KFD_CHECK(m.nv_rows==70720 && m.lm_pin==shape.lm_host_bytes(70720,row) && !m.head_screen);
    }
    // The CUDA LM's staging pins do not fit. The FFN-only route still
    // fits, and its optional screen must not be disabled by the failed LM.
    b.lm_pin_free=0;
    const auto no_lm=native_lm_decision(19968,26,false,true,shape,b,202048,131328,true,10*MiB,true,0,true);
    KFD_CHECK(no_lm.ffn.enabled && no_lm.ffn.split_blocks==26 && !no_lm.nv_rows &&
              !no_lm.lm_pin && !no_lm.lm_cuda && no_lm.head_screen);
    // Neither measured 131328 AMD rows nor unsplit 202048 rows fit the
    // AMD budget. A smaller prefix fits the same explicit FFN split. The
    // opt-in must use actual CUDA weight+stage bytes, not a spare 2 GiB.
    const NativeLmResources tight{small_ff,small_base,1080*MiB+65536*small_row,850*MiB,64*MiB,202048*small_row};
    const auto rescued=native_lm_decision(inter,4,false,true,small,tight,202048,131328,false,0,true,0,true);
    KFD_CHECK(rescued.ffn.enabled && rescued.ffn.split_blocks==4 && rescued.amd_rows<=65536 &&
              rescued.amd_rows+rescued.nv_rows==202048 && !rescued.legacy_geometry);
    KFD_CHECK(!native_lm_decision(inter,4,true,true,small,tight,202048,131328,false,0,true,0,true).ffn.enabled);
    KFD_CHECK(!native_lm_decision(inter,4,false,true,small,tight,202048,131328,false,0,false,0,false).ffn.enabled);
    // A malformed/truncated row layout never grants a split or undercounts
    // the full unsplit head when deciding the FFN-only fallback.
    auto odd=tight; odd.lm_bytes++;
    KFD_CHECK(!native_lm_decision(inter,4,false,true,small,odd,202048,131328,false,0,true,0,true).ffn.enabled);

    // End-to-end AR objective oracle: enumerate *all* valid FFN block /
    // vocabulary prefix pairs and the unsplit fallback. Do not test only
    // the candidate's own feasibility or assume its chosen k is optimal.
    unsigned joint_cases=0,changed=0;
    for(uint64_t weight:{32*MiB,128*MiB,1024*MiB}) for(int v:{4096,32768,202048})
      for(uint64_t ac:{500*MiB,900*MiB,1500*MiB}) for(uint64_t nc:{520*MiB,900*MiB,1400*MiB}) {
        auto sh=small; sh.transfer=HeteroTransferProfile::gen3x4();
        sh.transfer.nv_d2h_us=4.7; sh.transfer.nv_h2d_us=7.1;
        const uint64_t per=weight/16;
        auto ffn_time=[&](uint32_t k) {return std::max(double(16-k)*double(per)/624.e9,
            double(k)*double(per)/360.e9+sh.relay_ms(1,false)*1e-3);};
        const auto bp=HeteroSplitPlan::compute(inter,0,false,weight,small_base+uint64_t(v)*small_row,ac,nc,true,sh);
        const auto got=GenericLmPartition::compute(inter,0,0,weight,small_base,ac,nc,64*MiB,v,small_row,true,sh,bp,true);
        const auto old=GenericLmPartition::compute(inter,0,0,weight,small_base,ac,nc,64*MiB,v,small_row,true,sh,bp);
        double min=bp.enabled?ffn_time(bp.split_blocks)+double(v)*double(small_row)/624.e9:
                                 std::numeric_limits<double>::infinity();
        bool found=false;
        for(uint32_t k=1;k<=12;++k)for(int a=128;a<=v-32;a+=128) {
            const uint32_t n=v-a;
            const auto reserve=GenericLmPartition::reserve_nv(sh,n,small_row);
            if(reserve>nc || sh.lm_host_bytes(n,small_row)>64*MiB ||
               !HeteroSplitPlan::compute(inter,k,false,weight,small_base+uint64_t(a)*small_row,ac,nc-reserve,true,sh).enabled)continue;
            const double step=ffn_time(k)+std::max(double(a)*double(small_row)/624.e9,
                                           double(n)*double(small_row)/360.e9+sh.lm_wire_seconds());
            if(step<min){found=true;min=step;}
        }
        KFD_CHECK(got.ffn.enabled==found);
        if(found) {
            KFD_CHECK(ffn_time(got.ffn.split_blocks)+got.estimated_seconds==min);
            ++joint_cases;
            if(!old.ffn.enabled || ffn_time(old.ffn.split_blocks)+old.estimated_seconds>min)++changed;
        }
    }
    KFD_CHECK(joint_cases && changed);
    std::cout<<"Joint AR oracle: "<<joint_cases<<" split optima, "<<changed
             <<" improve over distance-first selection (host estimates only)\n";

}

static void test_df2_sm86_work_plan() {
    using namespace strata::kernels;
    for (int width: {512,1024,1536,2048,2560,3072}) for (int d=1;d<=7;++d)
        for (int causal=0;causal<=1;++causal) for (int flags=0;flags<8;++flags) {
            const auto p=Df2Sm86WorkPlan::make(width,width,d,causal,flags&1,flags&2,flags&4);
            KFD_CHECK(p.mask_reuse==bool(flags&1));
            KFD_CHECK(p.selector_offset==((flags&2)?width:0));
            const bool cut=causal && d<7 && (flags&4);
            KFD_CHECK(p.terminal_live==(cut?d+1:8) && p.terminal_begin==(cut?1:0));
            KFD_CHECK(p.terminal_rows==(cut?d:8));
            KFD_CHECK(p.terminal_rows+p.terminal_begin>=d+1);
        }
    KFD_CHECK(!Df2Sm86WorkPlan::make(4096,4096,3,true,true,true,true).mask_reuse);
    KFD_CHECK(!Df2Sm86WorkPlan::make(2048,1024,3,true,true,true,true).selector_offset);
    for(int ctx=1;ctx<=8;++ctx) {
        bool seen[16]{};
        for(int block=0;block<ctx+8;++block) {
            const int i=df2_sm86_rope_slot(block,ctx);
            KFD_CHECK(i>=0 && i<16 && !seen[i]); seen[i]=true;
        }
        for(int i=0;i<16;++i) KFD_CHECK(seen[i]==(i<ctx || i>=8));
    }
}

static void test_df2_attention_tiles() {
    using namespace strata::kernels;
    for (int anchor=0; anchor<4100; ++anchor) for (int window : {1,7,128,129,512,2048}) {
        const int lo=std::max(0,anchor-window+1), nkeys=anchor-lo+8;
        const int live=df2_live_attention_chunks(anchor,window);
        for (int c=0;c<17;++c) KFD_CHECK((c<live)==(c*128<nkeys));
        // Empty slots can contain stale values from an earlier long request.
        // The new merge must not read them and must preserve live order.
        float oldm=-INFINITY,newm=-INFINITY,oldv=0,newv=0;
        float maxima[17], stale[17];
        for(int c=0;c<17;++c) {
            maxima[c]=(c<live && (c+anchor)%5!=0)?float(c%7-4):-INFINITY;
            stale[c]=c<live?maxima[c]:10000.0f;
            oldm=std::fmax(oldm,maxima[c]);
            if(c<live) newm=std::fmax(newm,stale[c]);
        }
        for(int c=0;c<17;++c) if(maxima[c]!=-INFINITY)
            oldv=std::fma(float(c+1),std::exp(maxima[c]-oldm),oldv);
        for(int c=0;c<live;++c) if(stale[c]!=-INFINITY)
            newv=std::fma(float(c+1),std::exp(stale[c]-newm),newv);
        KFD_CHECK(oldm==newm && std::memcmp(&oldv,&newv,sizeof(float))==0);
    }
    for(int nh=4;nh<=128;nh+=4) for(int nkv=1;nkv<=32;++nkv) {
        const bool good=nkv<=nh/4 && (nh/4)%nkv==0;
        KFD_CHECK(df2_tc_group_geometry(nh,nkv)==good);
        if(!good) continue;
        for(int g=0;g<nh/4;++g) {
            const int kh=df2_tc_kv_head(g,nh,nkv);
            KFD_CHECK(kh>=0 && kh<nkv && kh==g/(nh/4/nkv));
            for(int row=0;row<8;++row) for(int h=0;h<4;++h) {
                KFD_CHECK(df2_tc_query_head_index(row,g,h,nh)==row*nh+g*4+h);
            }
        }
    }
    KFD_CHECK(!df2_tc_group_geometry(7,2) && !df2_tc_group_geometry(16,3));
}

static void test_df2_bf16_ring_contract() {
    using namespace strata::kernels;
    for (int major : {7,8,9}) for(int minor : {0,6,9}) {
        for(bool generic : {false,true}) for(bool tc : {false,true}) {
            KFD_CHECK(df2_bf16_ring_admitted(major,minor,32,8,generic,tc)==(major==8&&minor==6&&tc));
            KFD_CHECK(df2_bf16_ring_admitted(major,minor,16,2,generic,tc)==(major==8&&minor==6&&generic&&tc));
            KFD_CHECK(!df2_bf16_ring_admitted(major,minor,16,3,generic,tc));
        }
    }
    for(int kv : {1,2,8}) for(int slots : {1,7,128,2048}) {
        const uint64_t bytes=uint64_t{2}*kv*slots*128;
        KFD_CHECK(df2_ring_plane_bytes(slots,kv,128,true)==bytes);
        KFD_CHECK(df2_ring_plane_bytes(slots,kv,128,false)==2*bytes);
        for(int p=0;p<slots+2;++p) for(int h=0;h<kv;++h) {
            const size_t i=df2_ring_element(h,p%slots,slots,128,0);
            KFD_CHECK(i==((size_t)h*slots+p%slots)*128 && (i+127)*2<bytes);
            KFD_CHECK(i%4==0);
        }
    }
    // Bitwise model of finite F32->BF16 round-to-nearest-even. Repeated
    // conversion of the same source vs preconverting the immutable ring.
    uint32_t rnd=0x435553u;
    auto rne=[](uint32_t bits)->uint16_t {return uint16_t((bits+0x7fff+((bits>>16)&1))>>16);};
    for(uint32_t u=0;u<65536;++u) if ((u&0x7f80)!=0x7f80) KFD_CHECK(rne(u<<16)==u);
    for(unsigned i=0;i<100000;++i) {
        rnd=rnd*1664525u+1013904223u;
        if((rnd&0x7f800000)==0x7f800000) continue;
        const uint16_t stored=rne(rnd);
        KFD_CHECK(stored==rne(rnd));
        if((stored&0x7f80)!=0x7f80) KFD_CHECK(rne(uint32_t(stored)<<16)==stored);
    }
}

static void test_df2_head_upload_plan() {
    using namespace strata::kernels;
    KFD_CHECK(df2_head_wire_row_bytes(14,2048)==1680);
    KFD_CHECK(df2_head_wire_row_bytes(8,2048)==2176);
    KFD_CHECK(df2_head_wire_row_bytes(30,2048)==4096);
    KFD_CHECK(!df2_head_wire_row_bytes(14,2049) && !df2_head_wire_row_bytes(12,2048));
    const int32_t good[]{0,3,1}, bad[]{0,4,1}, neg[]{-1,0,1};
    KFD_CHECK(df2_head_mapping_admitted(3,4,good) && df2_head_mapping_admitted(4,4,nullptr));
    KFD_CHECK(!df2_head_mapping_admitted(3,4,bad) && !df2_head_mapping_admitted(3,4,neg));
    KFD_CHECK(!df2_head_mapping_admitted(5,4,nullptr) && !df2_head_mapping_admitted(1,0,nullptr));
    uint64_t base=123,owned=100,total=base+owned;
    for(uint64_t next : {25u,0u,123u,250u}) {
        KFD_CHECK(df2_head_uncharge(total,owned) && total==base && owned==0);
        total+=next; owned=next;
    }
    owned=total+1;
    const auto prev=total;
    KFD_CHECK(!df2_head_uncharge(total,owned) && total==prev && owned==prev+1);

    const size_t cap=df2_q6_head_stage_blocks(10000000,true);
    KFD_CHECK(cap*210<=4u*1024*1024 && (cap+1)*210>4u*1024*1024);
    for(size_t total : {size_t{1},cap-1,cap,cap+1,cap*2+7,size_t{202048}*8,size_t{248320}*10}) {
        const size_t n=df2_q6_head_stage_blocks(total,true);
        KFD_CHECK(n<=cap && n<=total && df2_q6_head_stage_blocks(total,false)==total);
        size_t seen=0;
        for(size_t first=0;first<total;first+=n) {
            const auto live=std::min(n,total-first);
            KFD_CHECK(first==seen && live>0);
            // One global block range maps into the four packed planes;
            // no destination bytes overlap with adjacent ranges.
            for(size_t stride : {128u,64u,16u,2u}) {
                KFD_CHECK((first+live)*stride<=total*stride);
                KFD_CHECK(first*stride+live*stride==(first+live)*stride);
            }
            seen+=live;
        }
        KFD_CHECK(seen==total);
    }
}

static void test_df2_pack_upload_plan() {
    using namespace strata::kernels;
    for (bool q4 : {false,true}) for(int rows : {8,24,256}) for(int cols : {512,2048,10240}) {
        size_t rowb=(cols/32)*(q4?18:34);
        for(size_t cap : {rowb*8,rowb*19,rowb*rows,size_t{4u<<20}}) {
            const Df2PackTilePlan plan=Df2PackTilePlan::make(rows,cols,rowb*rows,q4,cap);
            KFD_CHECK(plan.chunk_rows>=8 && plan.chunk_rows%8==0 && plan.row_bytes==rowb);
            size_t covered=0;
            for(int first=0;first<rows;first+=plan.chunk_rows) {
                const int count=std::min(plan.chunk_rows,rows-first);
                KFD_CHECK(count%8==0 && count*rowb<=cap);
                const auto qoff=plan.quant_offset(first),doff=plan.scale_offset(first);
                for(int r=0;r<count;++r) for(int b=0;b<cols/32;++b) {
                    const size_t actual_q=qoff+(r/8)*8*cols/(q4?2:1)+(b/16)*(q4?2048:4096)+(r%8)*(q4?256:512)+(b%16)*(q4?16:32);
                    const size_t global_q=((first+r)/8)*8*cols/(q4?2:1)+(b/16)*(q4?2048:4096)+((first+r)%8)*(q4?256:512)+(b%16)*(q4?16:32);
                    const size_t actual_d=doff+(r/8)*8*(cols/32)*2+(b/16)*256+(r%8)*32+(b%16)*2;
                    const size_t global_d=((first+r)/8)*8*(cols/32)*2+(b/16)*256+((first+r)%8)*32+(b%16)*2;
                    KFD_CHECK(actual_q==global_q && actual_d==global_d);
                }
                covered+=count;
            }
            KFD_CHECK(covered==size_t(rows));
        }
    }
    KFD_CHECK(!Df2PackTilePlan::make(7,512,7*16*34,false,4096).chunk_rows);
    KFD_CHECK(!Df2PackTilePlan::make(8,513,4096,false,4096).chunk_rows);
    KFD_CHECK(!Df2PackTilePlan::make(8,512,1,false,4096).chunk_rows);
    KFD_CHECK(!Df2PackTilePlan::make(8,512,8*16*34,false,4096).chunk_rows);
}

static void test_df2_sorted_runs() {
    using namespace strata::kernels;
    struct Candidate {float score; int id;};
    auto better=[](Candidate a,Candidate b) {
        return a.score > b.score || (a.score==b.score && a.id<b.id);
    };
    constexpr int runs=64, width=16;
    uint32_t rng=0x8badf00du;
    for (int trial=0;trial<256;++trial) {
        float vals[runs][width]{};
        int32_t ids[runs][width]{};
        Df2RunHead head[runs]{};
        std::vector<Candidate> flat;
        for (int r=0;r<runs;++r) {
            std::vector<Candidate> sorted;
            for (int k=0;k<width;++k) {
                rng=rng*1664525u+1013904223u;
                if (trial==0 || (rng%19)==0) continue;
                float v=(rng%23)==0 ? std::numeric_limits<float>::infinity() :
                    (float)(static_cast<int>(rng%13)-6);
                sorted.push_back({v,r*width+k});
            }
            std::sort(sorted.begin(),sorted.end(),better);
            flat.insert(flat.end(),sorted.begin(),sorted.end());
            for (int k=0;k<width;++k) {
                vals[r][k]=k<(int)sorted.size()?sorted[k].score:-std::numeric_limits<float>::infinity();
                ids[r][k]=k<(int)sorted.size()?sorted[k].id:-1;
            }
            head[r].load(vals[r],ids[r],width);
        }
        std::sort(flat.begin(),flat.end(),better);
        for(int k=0;k<width;++k) {
            Candidate best{-std::numeric_limits<float>::infinity(),INT32_MAX}; int run=-1;
            for(int r=0;r<runs;++r) if(head[r].valid()) {
                const Candidate c{head[r].value.score,head[r].value.index};
                if(better(c,best)) {best=c;run=r;}
            }
            if(k<(int)flat.size()) KFD_CHECK(best.score==flat[k].score && best.id==flat[k].id);
            else KFD_CHECK(run==-1);
            if(run>=0) head[run].advance(vals[run],ids[run],width);
        }
    }
}

static void test_hetero_repack_budget() {
    using namespace cuda_ffn;
    DeviceInfo small{}, large{}, incompatible{};
    small.available = true; small.cc_major = 8; small.cc_minor = 6;
    small.total_vram_bytes = 8ull << 30; small.free_vram_bytes = 7ull << 30;
    large = small; large.device_index = 1; large.total_vram_bytes = 12ull << 30;
    large.free_vram_bytes = 11ull << 30;
    incompatible = large; incompatible.cc_minor = 0; incompatible.free_vram_bytes = 12ull << 30;
    KFD_CHECK(large.better_than(small) && !small.better_than(large));
    KFD_CHECK(!incompatible.better_than(small) && !small.better_than(small));
    large.free_vram_bytes = large.total_vram_bytes + 1;
    KFD_CHECK(!large.supports_native_ffn());

    constexpr size_t row = 97, rows = 40, stride = 151;
    constexpr size_t cap = row * 17;
    std::vector<uint8_t> source(rows * stride), stage(2 * cap), result(rows * row);
    for (size_t i = 0; i < source.size(); ++i) source[i] = static_cast<uint8_t>(i * 41);
    size_t count = 0;
    auto submit = [&](int slot, const uint8_t* data, size_t offset, size_t bytes) {
        KFD_CHECK(slot == static_cast<int>(count++ % 2));
        KFD_CHECK(offset % (8 * row) == 0 && bytes % (8 * row) == 0 && bytes <= cap);
        std::memcpy(result.data() + offset, data, bytes);
        return true;
    };
    KFD_CHECK(stage_weight_upload(stage.data(), cap, source.data(), rows, row, stride,
                                  [](int) { return true; }, submit, 8));
    KFD_CHECK(count == 3);
    for (size_t r = 0; r < rows; ++r)
        KFD_CHECK(std::memcmp(result.data() + r * row, source.data() + r * stride, row) == 0);
    KFD_CHECK(!stage_weight_upload(stage.data(), row * 7, source.data(), rows, row, stride,
                                  [](int) { return true; }, submit, 8));
    KFD_CHECK(!stage_weight_upload(stage.data(), cap, source.data(), rows - 1, row, stride,
                                  [](int) { return true; }, submit, 8));
}

static void test_iq3_row_native_scales() {
    using namespace cuda_ffn;
    int seen[128]{};
    for(int t=0;t<128;++t) {
        const int r=Iq3ScaleTileLayout::row_thread(t),b=Iq3ScaleTileLayout::block_thread(t);
        ++seen[Iq3ScaleTileLayout::shared_slot(b,r)];
    }
    for(auto n:seen)KFD_CHECK(n==1);
    // Each warp covers four rows * eight blocks. Both direct shared writes
    // and the eight consumer row groups for a fixed block hit unique banks.
    for(int w=0;w<4;++w) {
        bool banks[32]{};
        for(int t=w*32;t<(w+1)*32;++t) {
            const int bank=Iq3ScaleTileLayout::shared_slot(Iq3ScaleTileLayout::block_thread(t),Iq3ScaleTileLayout::row_thread(t))%32;
            KFD_CHECK(!banks[bank]);banks[bank]=true;
        }
    }
    for(int b=0;b<8;++b)for(int half=0;half<2;++half) {
        bool banks[32]{};
        for(int r=half*8;r<half*8+8;++r) {
            const int bank=Iq3ScaleTileLayout::shared_slot(b,r)%32;
            KFD_CHECK(!banks[bank]);banks[bank]=true;
        }
    }
    for(int h:{256,4096,6656}) for(int m:{1,8,16,65,128,511}) {
        const int blocks=h/32;
        std::vector<int8_t> x(static_cast<size_t>(h)*m,17);
        std::vector<float> rm(m*blocks),bm(m*blocks);
        for(int r=0;r<m;++r)for(int b=0;b<blocks;++b)rm[r*blocks+b]=bm[b*m+r]=float(r*blocks+b+1);
        for(int first=0;first<m;first+=64) {
            const int rows=std::min(64,m-first);const I8RelayChunk c{rows,h};
            for(auto [g,u]:{std::pair{18u,21u},{12u,21u},{18u,14u},{12u,13u}}) {
                for(bool native:{false,true}) for(bool input_rm:{false,true}) {
                    std::vector<int8_t> buf(c.bytes()+32,-1);
                    const bool got=c.stage(buf.data(),x.data(),input_rm?rm.data():bm.data(),m,first,input_rm,g,u,native);
                    const bool expect=input_rm&&((g<=14 && u<=14)||(native&&rows>1));
                    KFD_CHECK(got==expect);
                    const float* sc=c.scales(buf.data());
                    for(int r=0;r<rows;++r)for(int b=0;b<blocks;++b) {
                        const size_t i=got?Iq3ScaleTileLayout::global_index(r,b,blocks):size_t(b)*rows+r;
                        KFD_CHECK(sc[i]==rm[(first+r)*blocks+b]);
                    }
                    for(size_t i=c.bytes();i<buf.size();++i)KFD_CHECK(buf[i]==-1);
                    const I8ReplayShape replay{rows,true,I8RelayChunk::keep_rows_for(g,u,native&&rows>1)};
                    KFD_CHECK(replay.matches(rows,true,got,false)==(input_rm||!replay.row_scales));
                }
            }
        }
    }
}

static void test_hetero_relay() {
    using namespace cuda_ffn;
    hetero::GttHeteroSyncBlock sync{};
    sync.release_remaining(3, 51);
    for (int i = 0; i < 52; ++i) {
        KFD_CHECK(sync.in_ready[i].seq == 0);
        KFD_CHECK(sync.out_ready[i].seq == (i >= 3 && i < 51 ? 1u : 0u));
    }
    constexpr int h = 6656, blocks = h / 32;
    for (int m : {1, 8, 16, 32, 64, 65, 113, 128, 512}) {
        std::vector<int8_t> x(m * h);
        std::vector<float> rm(m * blocks), bm(m * blocks);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<int8_t>(i * 17 + i / h);
        for (int r = 0; r < m; ++r)
            for (int b = 0; b < blocks; ++b)
                rm[r * blocks + b] = bm[b * m + r] = static_cast<float>(r * blocks + b + 1);
        for (int start = 0; start < m; start += 64) {
            const int mc = std::min(64, m - start);
            const I8RelayChunk chunk{mc, h};
            KFD_CHECK(chunk.bytes() == static_cast<size_t>(mc) * (h + blocks * 4));
            for (bool row_major : {false, true}) {
                for (auto [g, u] : {std::pair{12u, 13u}, {14u, 12u}, {18u, 21u}, {12u, 21u}, {18u, 13u}}) {
                    std::vector<int8_t> buf(chunk.bytes() + 32, -1);
                    const auto keep_rows = chunk.stage(buf.data(), x.data(), row_major ? rm.data() : bm.data(),
                                                       m, start, row_major, g, u);
                    KFD_CHECK(keep_rows == (row_major && g <= 14 && u <= 14));
                    const I8ReplayShape replay{mc, mc > 1, I8RelayChunk::keep_rows_for(g, u)};
                    const bool compatible = row_major || g > 14 || u > 14;
                    KFD_CHECK(replay.matches(mc, mc > 1, keep_rows, false) == compatible);
                    KFD_CHECK(!replay.matches(mc + 1, mc > 1, keep_rows, false));
                    KFD_CHECK(!replay.matches(mc, mc <= 1, keep_rows, false));
                    KFD_CHECK(!replay.matches(mc, mc > 1, keep_rows, true));
                    KFD_CHECK(!I8ReplayShape{}.matches(mc, false, false, false));
                    KFD_CHECK(!std::memcmp(buf.data(), x.data() + start * h, mc * h));
                    const float* sc = chunk.scales(buf.data());
                    KFD_CHECK((reinterpret_cast<uintptr_t>(sc) & 3u) == 0);
                    for (int r = 0; r < mc; ++r)
                        for (int b = 0; b < blocks; ++b)
                            KFD_CHECK(sc[keep_rows ? r * blocks + b : b * mc + r] == bm[b * m + start + r]);
                    for (size_t i = chunk.bytes(); i < buf.size(); ++i) KFD_CHECK(buf[i] == -1);
                }
            }
        }
    }
    for (int pf : {16, 64, 512}) {
        const auto layout = hetero::HeteroGttLayout::compute(h, 32, pf);
        const uint64_t rows = std::max(32, pf);
        for (int s = 0; s < 2; ++s) {
            KFD_CHECK(layout.off_x_i8[s] + rows * h <= layout.off_x_sc[s]);
            KFD_CHECK(layout.off_x_sc[s] + rows * blocks * sizeof(float) <= layout.off_y_f32[s]);
            KFD_CHECK(layout.off_y_f16[s] == layout.off_y_f32[s]);
            KFD_CHECK(layout.off_y_f32[s] + rows * h * sizeof(float) <=
                      (s ? layout.total_bytes : layout.off_x_i8[1]));
        }
    }
}

static void test_weight_upload_layer_continuation() {
    using namespace cuda_ffn;
    constexpr size_t cap=256;
    std::array<uint8_t,cap*2> staging{};
    struct Pending {const uint8_t* p{};size_t offset{},size{},matrix{};};
    Pending pending[2]{};
    WeightUploadSlots cursor;
    size_t submitted=0,waited=0;
    // Gate / Up / Down different wire row sizes, including one strided
    // column slice. The two slot owners persist across tensor boundaries.
    const size_t rows[]{24,16,40}, row_b[]{24,16,28}, stride[]{24,16,48};
    std::array<std::vector<uint8_t>,3> raw,got,expected;
    auto consume=[&](int slot) {
        auto& p=pending[slot];
        KFD_CHECK(p.p && p.offset+p.size<=got[p.matrix].size());
        std::memcpy(got[p.matrix].data()+p.offset,p.p,p.size);p={};++waited;
        return true;
    };
    for(size_t m=0;m<3;++m) {
        raw[m].resize(rows[m]*stride[m]);got[m].resize(rows[m]*row_b[m]);expected[m].resize(got[m].size());
        for(size_t i=0;i<raw[m].size();++i)raw[m][i]=static_cast<uint8_t>(i*71+m*29+(i>>3));
        copy_weight_rows(expected[m].data(),raw[m].data(),rows[m],row_b[m],stride[m]);
        auto submit=[&,m](int slot,const uint8_t* p,size_t off,size_t n) {
            KFD_CHECK(slot==static_cast<int>(submitted++&1) && !pending[slot].p);
            KFD_CHECK(n%row_b[m]==0 && n/row_b[m]%8==0 && n<=cap);
            pending[slot]={p,off,n,m};return true;
        };
        KFD_CHECK(stage_weight_upload(staging.data(),cap,raw[m].data(),rows[m],row_b[m],stride[m],
                                      consume,submit,8,&cursor));
    }
    KFD_CHECK(submitted==9 && waited==submitted-2);
    // Only the two final slot events remain live; the one GPU stream
    // fence drains them (no tensor-boundary full stream sync).
    for(int s=0;s<2;++s)if(pending[s].p)KFD_CHECK(consume(s));
    KFD_CHECK(waited==submitted && got==expected);
    auto no_wait=[](int){return false;};
    auto no_submit=[](int,const uint8_t*,size_t,size_t){return false;};
    WeightUploadSlots empty;
    KFD_CHECK(!stage_weight_upload(nullptr,cap,raw[0].data(),8,16,16,no_wait,no_submit,8,&empty));
    KFD_CHECK(!stage_weight_upload(staging.data(),cap,nullptr,8,16,16,no_wait,no_submit,8,&empty));
    KFD_CHECK(!stage_weight_upload(staging.data(),cap,raw[0].data(),8,16,SIZE_MAX,no_wait,no_submit,8,&empty));
    KFD_CHECK(!stage_weight_upload(staging.data(),cap,raw[0].data(),8,16,16,no_wait,no_submit,8,&empty));
    KFD_CHECK(!empty.pending[0]&&!empty.pending[1]&&empty.next==0);
}

static void test_split_upload() {
    using namespace hetero;
    constexpr uint64_t dims[] = {1024, 8};
    constexpr uint64_t transposed[] = {8, 1024};
    for (auto qt : {2u,3u,8u,12u,13u,14u,18u,20u,21u}) {
        const auto block = ggml_raw_block_bytes(qt);
        const auto bytes = block * 4 * 8;
        KFD_CHECK(valid_split_weight(dims, bytes, qt, 8, 1024));
        KFD_CHECK(!valid_split_weight(dims, bytes - block, qt, 8, 1024));
        KFD_CHECK(!valid_split_weight(transposed, bytes, qt, 8, 1024));
        std::vector<uint8_t> raw(bytes), amd, nv;
        for (size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<uint8_t>(i * 13);
        KFD_CHECK(slice_ffn_down_raw(raw.data(), qt, 8, 1024, 768, amd, nv));
        std::vector<uint8_t> part(nv.size());
        cuda_ffn::copy_weight_rows(part.data(), raw.data() + 3 * block, 8, block, 4 * block);
        KFD_CHECK(part == nv);
        // Defer simulated DMA until slot reuse. Read the original slot
        // then, so overwriting a pending transfer corrupts the comparison.
        for (bool strided : {false, true}) {
            const auto& expected = strided ? nv : raw;
            const auto row = expected.size() / 8;
            const auto* src = raw.data() + (strided ? 3 * block : 0);
            for (const auto capacity : {row, row * 3 + 1, row * 8}) {
                std::vector<uint8_t> slots(2 * capacity), result(expected.size());
                struct Pending { const uint8_t* ptr; size_t offset, bytes; };
                Pending pending[2]{};
                size_t sent = 0, waits = 0;
                auto consume = [&](int s) {
                    auto& transfer = pending[s];
                    KFD_CHECK(transfer.ptr && transfer.bytes <= capacity);
                    std::memcpy(result.data() + transfer.offset, transfer.ptr, transfer.bytes);
                    transfer = {};
                    return true;
                };
                auto submit = [&](int s, const uint8_t* data, size_t offset, size_t bytes) {
                    KFD_CHECK(s == static_cast<int>(sent++ % 2) && !pending[s].ptr);
                    KFD_CHECK(data == slots.data() + s * capacity && bytes % row == 0);
                    KFD_CHECK(offset + bytes <= result.size());
                    pending[s] = {data, offset, bytes};
                    return true;
                };
                KFD_CHECK(cuda_ffn::stage_weight_upload(slots.data(), capacity, src, 8, row,
                    strided ? 4 * block : 0, [&](int s) { ++waits; return consume(s); }, submit));
                KFD_CHECK(waits == (sent > 2 ? sent - 2 : 0));
                for (int s : {0, 1}) if (pending[s].ptr) consume(s);
                KFD_CHECK(result == expected);
            }
            std::vector<uint8_t> slots(2 * row);
            int transfers = 0;
            auto send = [&](int, const uint8_t*, size_t, size_t) { ++transfers; return true; };
            KFD_CHECK(!cuda_ffn::stage_weight_upload(slots.data(), row, src, 8, row,
                strided ? 4 * block : 0, [](int) { return false; }, send));
            KFD_CHECK(transfers == 2);
        }
        std::vector<uint8_t> staged;
        auto upload = [&](const uint8_t* data, uint64_t offset, uint64_t n) {
            KFD_CHECK(offset == staged.size());
            staged.insert(staged.end(), data, data + n);
            return true;
        };
        KFD_CHECK(upload_weight_rows(upload, raw.data(), 0, 8, 3 * block, 4 * block));
        KFD_CHECK(staged == amd);
    }
}

// Exercise the actual ABI packer and PM4 pointer writes without a GPU.
static void test_static_kernargs() {
    struct HostStorage {
        alignas(64) std::array<uint8_t, 4096> bytes{};
        bool zero_init_seen{false};
        Result<KfdBuffer> alloc_buffer(MemoryDomain domain, uint64_t size, bool) {
            return KfdBuffer{0x1'8000'0000ull, 0, size, bytes.data(), domain};
        }
        Result<KfdBuffer> alloc_buffer(MemoryDomain domain, uint64_t size, bool,
                                       uint64_t, bool, bool zero_init) {
            zero_init_seen = zero_init;
            return KfdBuffer{0x1'8000'0000ull, 0, size, bytes.data(), domain};
        }
    } host;
    KfdDriver drv;
    KernargArena arena;
    KFD_CHECK(arena.init(host, host.bytes.size()));
    std::array<uint32_t, 320> cmd{};
    pm4::StaticIB stream{cmd.data(), 0x3'0000'0000ull, 0, cmd.size()};
    elf::ResolvedKernel kernel{};
    kernel.entry_va = 0x1000;
    kernel.kernel_code_properties = 8;
    kernel.kernarg_size = 8;
    kernel.kernarg_preload = 1;
    auto emit = [&](uint64_t value) {
        KFD_CHECK(HsacoRegistry::emit_kernel(stream, arena, drv, kernel, 13, 2, 3, 32, 1, 1, value));
        return stream.size_dw - 8; // three user SGPRs, then DISPATCH_DIRECT
    };
    auto address = [&](unsigned i) { return cmd[i] | (uint64_t{cmd[i + 1]} << 32); };
    auto old = emit(1); // one-off commands emitted before recording
    arena.begin_static();
    auto a = emit(2);
    auto* patch = arena.peek_next_host_ptr();
    auto b = emit(3);
    kernel.kernarg_size += sizeof(elf::Cov5ImplicitArgs);
    auto c = emit(4);
    auto d = emit(5);
    stream.finalize();
    const auto before = cmd;
    // An undersized first tail, an empty slice, then room for one 64 B
    // and one 320 B record after aligning past the last command.
    std::array<uint32_t, 16> full{};
    const pm4::StaticIB tight{full.data(), 0x2'0000'0000ull, 8, full.size()};
    const auto first = (stream.size_dw + 15u) & ~15u;
    stream.capacity_dw = first + 96;
    const auto stats = arena.finish_static({&tight, nullptr, &stream});
    KFD_CHECK(stats.placed == 2 && stats.eligible == 3 && stats.bytes == 384);
    KFD_CHECK(address(a) == stream.gpu_va + first * 4 && address(c) == address(a) + 64);
    KFD_CHECK(cmd[first] == 2 && cmd[first + 16] == 4);
    elf::Cov5ImplicitArgs imp{};
    std::memcpy(&imp, cmd.data() + first + 18, sizeof(imp));
    KFD_CHECK(imp.block_count_x == 13 && imp.block_count_y == 2 && imp.block_count_z == 3);
    KFD_CHECK(address(old) == 0x1'8000'0000ull && address(d) == address(old) + 4 * 320);
    KFD_CHECK(address(b) == address(old) + (patch - host.bytes.data()));
    *patch = 42;
    KFD_CHECK(host.bytes[address(b) - address(old)] == 42);
    for (unsigned i = 0; i < cmd.size(); ++i) {
        if (i == a || i == a + 1 || i == c || i == c + 1 ||
            (first <= i && i < stream.capacity_dw)) continue;
        KFD_CHECK(cmd[i] == before[i]);
    }
    KFD_CHECK(arena.init(host, host.bytes.size(), MemoryDomain::GttCoherent, false));
    KFD_CHECK(!host.zero_init_seen);
    KFD_CHECK(arena.init(host, host.bytes.size()));
    KFD_CHECK(host.zero_init_seen);
}

static void test_rotg4_prepared_query() {
    using namespace strata::kfd::kv2bit;
    constexpr uint64_t q=0x100000, out=0x200000, cap=16*32*128*4;
    KFD_CHECK(!prepared_rotg4_q_plan(false,32,2,128,1,32,q,cap,out,cap));
    for (uint32_t rows=1;rows<=64;++rows) {
        for(uint32_t splits: {4u,8u,16u,32u}) {
            const auto plan=prepared_rotg4_q_plan(true,32,2,128,rows,splits,q,cap,out,cap);
            KFD_CHECK(bool(plan)==(rows<=16&&splits>=16&&rows*32*splits<=8192));
            if(plan) {
                KFD_CHECK(plan->bytes==uint64_t(rows)*32*128*sizeof(float));
                KFD_CHECK(plan->heads==32&&plan->rows==rows);
            }
        }
    }
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,cap,q,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,cap,q+4,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,cap,out,16383));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,16383,out,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,cap,UINT64_MAX-3,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,0,cap,out,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,1,32,q,cap,out+2,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,4,128,1,32,q,cap,out,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,64,1,32,q,cap,out,cap));
    KFD_CHECK(!prepared_rotg4_q_plan(true,32,2,128,0,32,q,cap,out,cap));
}
static void test_rotg4_tree_pair_plan() {
    using namespace strata::kfd::kv2bit;
    for(uint32_t rows=0;rows<=32;++rows) {
        for(bool flag:{false,true}) for(bool masks:{false,true}) for(bool tree:{false,true}) {
            const auto plan=rotg4_tree_pair_plan(flag,32,2,128,rows,masks?0x1000:0,
                tree?0x2000:0,tree?0x3000:0);
            KFD_CHECK(bool(plan)==(flag&&masks&&tree&&rows==16));
            if(plan) KFD_CHECK(plan->grid_x==8&&plan->grid_y==8);
        }
    }
    KFD_CHECK(!rotg4_tree_pair_plan(true,32,4,128,16,0x1000,0x2000,0x3000));
    KFD_CHECK(!rotg4_tree_pair_plan(true,32,2,64,16,0x1000,0x2000,0x3000));
    KFD_CHECK(!rotg4_tree_pair_plan(true,32,2,128,16,0x1001,0x2000,0x3000));
    KFD_CHECK(!rotg4_tree_pair_plan(true,32,2,128,16,0x1000,0x2002,0x3000));
}
static void test_coalesced_kv_dma() {
    ChatParkPlan p;
    p.count=3;p.bytes=64;
    p.spans[0]={0x1000,16};p.spans[1]={0x1010,16};p.spans[2]={0x2000,32};
    const auto baseline=p.packets(0x3000,64,false,0x4000,1,false);
    const auto combined=p.packets(0x3000,64,false,0x4000,1,true);
    const auto restored=p.packets(0x3000,64,true,0x4000,1,true);
    KFD_CHECK(baseline&&combined&&restored);
    KFD_CHECK(baseline->count==25&&combined->count==18&&restored->count==18);
    KFD_CHECK(combined->words[1]==31&&combined->words[3]==0x1000&&combined->words[5]==0x3000);
    KFD_CHECK(restored->words[1]==31&&restored->words[3]==0x3000&&restored->words[5]==0x1000);
    const auto zeros=p.clear_packets(0x4000,2,true,true);
    KFD_CHECK(zeros&&zeros->count==14&&zeros->bytes_cleared==64);
    KFD_CHECK(zeros->words[1]==0x1000&&zeros->words[4]==31);
    p.bytes=63;
    KFD_CHECK(!p.packets(0x3000,64,false,0x4000,1,true));
    SwaCheckpointPlan ckpt;
    ckpt.count=3;ckpt.bytes=64;
    ckpt.spans[0]={0x1000,0x3000,16};
    ckpt.spans[1]={0x1010,0x3010,16};
    ckpt.spans[2]={0x1020,0x4000,32};
    const auto merged=ckpt.packets(0x5000,1,false,true);
    KFD_CHECK(merged&&merged->count==18&&merged->words[1]==31);
    ckpt.bytes=63;KFD_CHECK(!ckpt.packets(0x5000,1,false,true));
    http_serve::KfdServeStatus status{};
    status.gpu2_completed_steps=2;status.gpu2_completed_nv_h2d_bytes=123456789;
    status.gpu2_completed_nv_d2h_bytes=321;status.gpu2_omitted_tail_layers=4;
    status.gpu2_omitted_relay_bytes=99;
    const auto json=status.to_json();
    KFD_CHECK(json.find("\"completed_steps\":2")!=std::string::npos);
    KFD_CHECK(json.find("\"completed_nv_h2d_bytes\":123456789")!=std::string::npos);
    KFD_CHECK(json.find("\"omitted_relay_bytes\":99")!=std::string::npos);
}

int main() {
    test_coalesced_kv_dma();
    test_rotg4_tree_pair_plan();
    test_rotg4_prepared_query();
    test_static_kernargs();
    test_mma_outputs();
    test_weight_upload_layer_continuation();
    test_split_upload();
    test_ampere_stage_contract();
    test_ampere_q6_fused_contract();
    test_hetero_relay_boundary_safety();
    test_cuda_ffn_execution_safety();
    test_cuda_wide_compact_layout();
    test_cuda_relay_batch_plan();
    test_cuda_iq4nl_q41_contract();
    test_cuda_block32_shared_x_contract();
    test_cuda_q4_0_tile8_contract();
    test_cuda_q8_tile8_contract();
    test_ampere_tail48_contract();
    test_ampere_dual_shape_graph();
    test_ampere_execution_receipt();
    test_cuda_ple_compact();
    test_df2_execution_bounds();
    test_df2_cuda_pack_index();
    test_df2_cuda_head_stage_contract();
    test_df2_cuda_pack_contract();
    test_df2_relay_packet();
    test_cuda_ple_dedup();
    test_df2_context_pipeline();
    test_cuda_lm_upload_layout();
    test_hetero_cuda_geometry_admission();
    test_generic_lm_partition();
    test_df2_sm86_work_plan();
    test_df2_attention_tiles();
    test_df2_bf16_ring_contract();
    test_df2_head_upload_plan();
    test_df2_pack_upload_plan();
    test_df2_sorted_runs();
    test_hetero_repack_budget();
    test_hetero_relay();
    test_iq3_row_native_scales();
    test_board_vram_budget();
    test_k_quant_bytes();
    test_reusable_rope_phase();
    test_ffn_down_inputs();
    test_prompt_ring();
    using T = strata::glimmer::SpecialTokens;
    constexpr int32_t reply[]{12, T::kEom, 13, T::kEot, 14, T::kEos};
    static_assert(T::through_stop(reply) == 4);
    static_assert(T::through_stop(std::span(reply).first(3)) == 3);
    static_assert(T::through_stop(std::span(reply).last(1)) == 1);
    static_assert(T::through_stop({}) == 0);
    // Linear KV stores must never wrap over the prefix needed by row zero.
    static_assert(prefill_rows(16, 2032, 2048, false) == 16);
    static_assert(prefill_rows(16, 2033, 2048, false) == 1);
    static_assert(prefill_rows(15, 0, 2048, false) == 1);
    static_assert(prefill_rows(17, 2048, 2048, true) == 16);
    static_assert(prefill_rows(7, 2048, 2048, true) == 7);
    static_assert(prefill_rows(1, 0, 2048, true) == 1);
    static_assert(parallel_prompt_rows(32, 32, false) == 16);
    static_assert(parallel_prompt_rows(16, 16, true) == 16);
    static_assert(parallel_prompt_rows(15, 15, true) == 1);
    static_assert(parallel_prompt_rows(15, 16, true) == 15);
    static_assert(parallel_prompt_rows(15, 16, false) == 1);
    static_assert(parallel_prompt_rows(3, 16, true) == 1);
    static_assert(parallel_prompt_rows(7, 8, true) == 7);
    static_assert(parallel_prompt_rows(7, 7, true) == 1);
    static_assert(parallel_prompt_rows(9, 15, true) == 1);
    static_assert(prompt_tile_width(4) == 8 && prompt_tile_width(8) == 8);
    static_assert(prompt_tile_width(9) == 16 && prompt_tile_width(16) == 16);
    static_assert(prompt_kv_capacity(2048, 2048) == 2048);
    static_assert(prompt_kv_capacity(2048, 4096) >= 2048 + 15);
    test_tree16();
    test_cwsr_rx7800xt();
    test_selected_card_vram_limit();
    test_vram_arena_zero_swap_cap();
    test_fp16_activation_bytes();
    test_elf64_loader_and_relocations();
    test_pm4_ib_and_sdma6_packets();
    test_adjacent_sdma_uploads();
    test_muse_reasoning_guard();
    std::cout << "[PASS] strata_kfd_native C++23 verification suite (0 HIP, 0 ROCr)\n";
    return 0;
}
