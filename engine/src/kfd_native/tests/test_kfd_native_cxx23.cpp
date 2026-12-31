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
#include "kfd_hetero_2gpu.hpp"
#include "strata/kernels/df2_topk_sorted_runs.hpp"
#include "strata/kernels/df2_sm86_work_plan.hpp"
#include "cuda_ffn_relay.hpp"
#include "strata/ngram/cuda_ple_compact.hpp"
#include "strata/core/cuda_dflash2_packet.hpp"
#include "kfd_sdma_pipeline.hpp"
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
    std::vector<uint8_t> elf_buf(sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr) + 512, 0);
    Elf64_Ehdr eh{};
    std::memcpy(eh.e_ident, ELFMAG, SELFMAG);
    eh.e_ident[EI_CLASS] = ELFCLASS64;
    eh.e_machine = EM_AMDGPU;
    eh.e_phoff = sizeof(Elf64_Ehdr);
    eh.e_phentsize = sizeof(Elf64_Phdr);
    eh.e_phnum = 1;
    std::memcpy(elf_buf.data(), &eh, sizeof(eh));

    Elf64_Phdr ph{};
    ph.p_type = PT_LOAD;
    ph.p_flags = PF_R | PF_X;
    ph.p_offset = sizeof(Elf64_Ehdr) + sizeof(Elf64_Phdr);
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
        ace.submit_wait_ib_step(0x1000, 7, ib, 0x2000, 8);
        KFD_CHECK(doorbell == 19 && write == 19); // WAIT, one combined IB, RELEASE
        KFD_CHECK((packets[10] & pm4::IB_SIZE_MASK) == ib.size_dw);
        ace.submit_wait_ib_step(0x1000, 9, projection, 0x2000, 10);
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
    ring.submit_ib_step(ib, 0x3'0000'0000ull, 42ull, false);
    assert(wptr == 12ull && db == 12ull); // 4 DW IB + 8 DW RELEASE_MEM
    assert(ring_mem[0] == pm4::pkt3(pm4::OP_INDIRECT_BUFFER, 3u, 0x00u));
    assert((ring_mem[3] & pm4::IB_VALID) != 0u);

    {
        std::array<uint32_t, 64> barrier{};
        volatile uint64_t write = 0, doorbell = 0;
        pm4::ComputeRing compute{barrier.data(), 63u, &write, &doorbell};
        compute.submit_release(0x300000000ull, 42u);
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
    KFD_CHECK(!paired.submit_ib_pair_step(ib, 0, 1, false, ib, 4, 2, true));
    KFD_CHECK(paired.put_dw == 116 && wptr == 12 && db == 12 && ring_mem == untouched);
    read_dw = 52;
    KFD_CHECK(paired.submit_ib_pair_step(ib, 0, 1, false, ib, 4, 2, true));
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

static void test_ffn_down_inputs() {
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

static void test_split_upload() {
    using namespace hetero;
    constexpr uint64_t dims[] = {1024, 8};
    constexpr uint64_t transposed[] = {8, 1024};
    for (auto qt : {12u, 13u, 14u, 18u, 21u}) {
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

int main() {
    test_static_kernargs();
    test_mma_outputs();
    test_split_upload();
    test_ampere_stage_contract();
    test_cuda_ple_compact();
    test_df2_relay_packet();
    test_cuda_ple_dedup();
    test_df2_context_pipeline();
    test_df2_sm86_work_plan();
    test_df2_sorted_runs();
    test_hetero_repack_budget();
    test_hetero_relay();
    test_board_vram_budget();
    test_k_quant_bytes();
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
