#include "glimmer_kfd_pipeline.hpp"
#include "hsaco_elf_loader.hpp"
#include "kfd_driver.hpp"
#include "kfd_ioctl_abi.hpp"
#include "pm4_ib_engine.hpp"
#include "sdma_v6_engine.hpp"
#include "vram_allocator.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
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

static void test_vram_arena_zero_swap_cap() {
    GpuVaArena arena;
    const uint64_t cap = 64ull << 20; // 64 MiB test cap
    auto res = arena.reserve(cap);
    assert(res.has_value());

    auto a1 = arena.alloc_va(MemoryDomain::VramData, 32ull << 20);
    assert(a1.has_value());
    assert((*a1 & (abi::kGpuPageSize - 1ull)) == 0);

    auto a2 = arena.alloc_va(MemoryDomain::VramData, 40ull << 20);
    assert(!a2.has_value());
    assert(a2.error().code == KfdErrc::VramCapExceeded);
    assert(arena.vram_used_bytes() == (32ull << 20));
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
    ib.emit_dispatch(kd, 60, 1, 1, 256, 1, 1, sgprs);
    ib.finalize();
    assert((ib.size_dw & 7u) == 0u);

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

int main() {
    test_cwsr_rx7800xt();
    test_vram_arena_zero_swap_cap();
    test_elf64_loader_and_relocations();
    test_pm4_ib_and_sdma6_packets();
    std::cout << "[PASS] strata_kfd_native C++23 verification suite (0 HIP, 0 ROCr)\n";
    return 0;
}
