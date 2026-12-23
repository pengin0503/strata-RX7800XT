#pragma once

#include "kfd_error.hpp"
#include "kfd_ioctl_abi.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <span>
#include <vector>

#ifndef EM_AMDGPU
#define EM_AMDGPU 224
#endif

namespace strata::kfd::elf {

inline constexpr std::size_t kIsaEntryAlign         = 256u;
inline constexpr std::size_t kGfx11PrefetchAlign    = 128u;
inline constexpr std::size_t kGfx11CodeEndTailBytes = 384u; // GFX11 INITIAL_INST_PREFETCH=3

// Exact AMDGPU ELF relocation types (LLVM include/llvm/BinaryFormat/ELFRelocs/AMDGPU.def)
enum : uint32_t {
    kR_AMDGPU_NONE       = 0u,
    kR_AMDGPU_ABS32_LO   = 1u,
    kR_AMDGPU_ABS32_HI   = 2u,
    kR_AMDGPU_ABS64      = 3u,
    kR_AMDGPU_REL32      = 4u,
    kR_AMDGPU_REL64      = 5u,
    kR_AMDGPU_REL32_LO   = 10u,
    kR_AMDGPU_REL32_HI   = 11u,
    kR_AMDGPU_RELATIVE64 = 13u,
};

// Exact 64-byte AMDHSA kernel descriptor (LLVM AMDHSAKernelDescriptor.h)
struct alignas(64) AmdhsaKernelDescriptor {
    uint32_t group_segment_fixed_size;      // 0x00
    uint32_t private_segment_fixed_size;    // 0x04
    uint32_t kernarg_size;                  // 0x08
    uint8_t  reserved0[4];                  // 0x0C
    int64_t  kernel_code_entry_byte_offset; // 0x10
    uint8_t  reserved1[20];                 // 0x18
    uint32_t compute_pgm_rsrc3;             // 0x2C (44)
    uint32_t compute_pgm_rsrc1;             // 0x30 (48)
    uint32_t compute_pgm_rsrc2;             // 0x34 (52)
    uint16_t kernel_code_properties;        // 0x38 (56)
    uint16_t kernarg_preload;               // 0x3A (58)
    uint8_t  reserved3[4];                  // 0x3C (60)
};
static_assert(sizeof(AmdhsaKernelDescriptor) == 64);
static_assert(offsetof(AmdhsaKernelDescriptor, kernel_code_entry_byte_offset) == 16);
static_assert(offsetof(AmdhsaKernelDescriptor, compute_pgm_rsrc3) == 44);
static_assert(offsetof(AmdhsaKernelDescriptor, compute_pgm_rsrc1) == 48);
static_assert(offsetof(AmdhsaKernelDescriptor, compute_pgm_rsrc2) == 52);
static_assert(offsetof(AmdhsaKernelDescriptor, kernel_code_properties) == 56);
static_assert(offsetof(AmdhsaKernelDescriptor, kernarg_preload) == 58);

// Exact 256-byte AMDHSA Code Object V5 implicitarg_ptr layout
// Verified from LLVM lib/Target/AMDGPU/AMDGPUHSAMetadataStreamer.cpp:612-718
struct alignas(8) Cov5ImplicitArgs {
    uint32_t block_count_x;         // 0x00
    uint32_t block_count_y;         // 0x04
    uint32_t block_count_z;         // 0x08
    uint16_t group_size_x;          // 0x0C
    uint16_t group_size_y;          // 0x0E
    uint16_t group_size_z;          // 0x10
    uint16_t remainder_x;           // 0x12
    uint16_t remainder_y;           // 0x14
    uint16_t remainder_z;           // 0x16
    uint64_t tool_correlation_id;   // 0x18
    uint64_t reserved_20;           // 0x20
    uint64_t global_offset_x;       // 0x28
    uint64_t global_offset_y;       // 0x30
    uint64_t global_offset_z;       // 0x38
    uint16_t grid_dims;             // 0x40
    uint8_t  reserved_42[6];        // 0x42
    uint64_t printf_buffer;         // 0x48
    uint64_t hostcall_buffer;       // 0x50
    uint64_t multigrid_sync_arg;    // 0x58
    uint64_t heap_v1;               // 0x60
    uint64_t default_queue;         // 0x68
    uint64_t completion_action;     // 0x70
    uint32_t dynamic_lds_size;      // 0x78
    uint8_t  reserved_7c[68];       // 0x7C
    uint32_t private_base;          // 0xC0
    uint32_t shared_base;           // 0xC4
    uint64_t queue_ptr;             // 0xC8
    uint8_t  reserved_d0[48];       // 0xD0
};
static_assert(sizeof(Cov5ImplicitArgs) == 256);
static_assert(offsetof(Cov5ImplicitArgs, global_offset_x) == 0x28);
static_assert(offsetof(Cov5ImplicitArgs, grid_dims) == 0x40);
static_assert(offsetof(Cov5ImplicitArgs, printf_buffer) == 0x48);
static_assert(offsetof(Cov5ImplicitArgs, hostcall_buffer) == 0x50);
static_assert(offsetof(Cov5ImplicitArgs, default_queue) == 0x68);
static_assert(offsetof(Cov5ImplicitArgs, completion_action) == 0x70);
static_assert(offsetof(Cov5ImplicitArgs, dynamic_lds_size) == 0x78);
static_assert(offsetof(Cov5ImplicitArgs, private_base) == 0xC0);
static_assert(offsetof(Cov5ImplicitArgs, shared_base) == 0xC4);
static_assert(offsetof(Cov5ImplicitArgs, queue_ptr) == 0xC8);

struct LoadedHsaco {
    uint64_t gpu_base_va{0};
    uint64_t load_bias{0};
    uint64_t alloc_size{0};
    uint8_t* host_ptr{nullptr};
    uint64_t min_vaddr{0};
};

// Loads all PT_LOAD segments into KFD EXECUTABLE memory with 256B ISA align + 384B prefetch tail.
template <typename GpuAllocFn>
Result<LoadedHsaco> load_hsaco_pt_load(std::span<const uint8_t> elf_bytes, GpuAllocFn&& gpu_alloc) {
    if (elf_bytes.size() < sizeof(Elf64_Ehdr)) {
        return make_error(KfdErrc::ElfInvalid, 0, "ELF64 header truncated");
    }
    Elf64_Ehdr ehdr{};
    std::memcpy(&ehdr, elf_bytes.data(), sizeof(ehdr));
    if (std::memcmp(ehdr.e_ident, ELFMAG, SELFMAG) != 0 ||
        ehdr.e_ident[EI_CLASS] != ELFCLASS64 ||
        ehdr.e_machine != EM_AMDGPU) {
        return make_error(KfdErrc::ElfInvalid, 0, "Not an ELF64 EM_AMDGPU .hsaco object");
    }

    uint64_t min_vaddr = ~0ull;
    uint64_t max_end   = 0ull;
    uint64_t exec_end  = 0ull;
    uint64_t max_align = abi::kGpuPageSize;

    std::vector<Elf64_Phdr> loads;
    for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
        const size_t ph_off = ehdr.e_phoff + static_cast<size_t>(i) * ehdr.e_phentsize;
        if (ph_off + sizeof(Elf64_Phdr) > elf_bytes.size()) {
            return make_error(KfdErrc::ElfInvalid, 0, "ELF64 program header out of bounds");
        }
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf_bytes.data() + ph_off, sizeof(ph));
        if (ph.p_type != PT_LOAD) continue;
        loads.push_back(ph);
        min_vaddr = std::min(min_vaddr, static_cast<uint64_t>(ph.p_vaddr));
        max_end   = std::max(max_end, static_cast<uint64_t>(ph.p_vaddr + ph.p_memsz));
        if (ph.p_flags & PF_X) {
            exec_end = std::max(exec_end, static_cast<uint64_t>(ph.p_vaddr + ph.p_memsz));
        }
        if (ph.p_align > max_align) max_align = ph.p_align;
    }
    if (loads.empty()) {
        return make_error(KfdErrc::ElfInvalid, 0, "No PT_LOAD segments in .hsaco");
    }

    const uint64_t base_align = std::max<uint64_t>(max_align, abi::kGpuPageSize);
    min_vaddr = abi::align_down(min_vaddr, base_align);
    const uint64_t padded_end = std::max(
        max_end,
        exec_end ? (abi::align_up(exec_end, kGfx11PrefetchAlign) + kGfx11CodeEndTailBytes) : max_end);
    const uint64_t alloc_size = abi::align_up(padded_end - min_vaddr, abi::kGpuPageSize);

    auto [gpu_va, host_ptr] = gpu_alloc(alloc_size, base_align);
    if (!gpu_va || !host_ptr || (gpu_va % kIsaEntryAlign) != 0) {
        return make_error(KfdErrc::MmapFailed, 0, "KFD executable allocation failed or misaligned");
    }

    std::memset(host_ptr, 0, alloc_size);
    for (const auto& ph : loads) {
        if (ph.p_offset + ph.p_filesz > elf_bytes.size()) {
            return make_error(KfdErrc::ElfInvalid, 0, "PT_LOAD segment exceeds ELF buffer");
        }
        const uint64_t dst_off = ph.p_vaddr - min_vaddr;
        std::memcpy(host_ptr + dst_off, elf_bytes.data() + ph.p_offset, ph.p_filesz);
    }

    return LoadedHsaco{
        .gpu_base_va = gpu_va,
        .load_bias   = gpu_va - min_vaddr,
        .alloc_size  = alloc_size,
        .host_ptr    = host_ptr,
        .min_vaddr   = min_vaddr,
    };
}

inline Result<void> apply_rela_entry(const LoadedHsaco& img,
                                     const Elf64_Rela& rela,
                                     uint64_t sym_va) noexcept {
    const uint32_t type = ELF64_R_TYPE(rela.r_info);
    const uint64_t P    = img.load_bias + rela.r_offset;
    const uint64_t B    = img.load_bias;
    const int64_t  A    = rela.r_addend;

    const uint64_t off_in_img = rela.r_offset - img.min_vaddr;
    const size_t width = (type == kR_AMDGPU_ABS64 || type == kR_AMDGPU_REL64 ||
                          type == kR_AMDGPU_RELATIVE64) ? 8u : 4u;
    if (off_in_img + width > img.alloc_size) {
        return make_error(KfdErrc::RelocationUnsupported, 0, "Relocation offset out of bounds");
    }
    uint8_t* slot = img.host_ptr + off_in_img;
    auto write_u32 = [&](uint32_t v) { std::memcpy(slot, &v, 4); };
    auto write_u64 = [&](uint64_t v) { std::memcpy(slot, &v, 8); };

    switch (type) {
        case kR_AMDGPU_NONE:
            return {};
        case kR_AMDGPU_RELATIVE64:
            write_u64(static_cast<uint64_t>(static_cast<int64_t>(B) + A));
            return {};
        case kR_AMDGPU_ABS64:
            write_u64(static_cast<uint64_t>(static_cast<int64_t>(sym_va) + A));
            return {};
        case kR_AMDGPU_REL64:
            write_u64(static_cast<uint64_t>(
                static_cast<int64_t>(sym_va) + A - static_cast<int64_t>(P)));
            return {};
        case kR_AMDGPU_REL32_LO: {
            const uint64_t val = static_cast<uint64_t>(
                static_cast<int64_t>(sym_va) + A - static_cast<int64_t>(P));
            write_u32(static_cast<uint32_t>(val & 0xFFFF'FFFFull));
            return {};
        }
        case kR_AMDGPU_REL32_HI: {
            const uint64_t val = static_cast<uint64_t>(
                static_cast<int64_t>(sym_va) + A - static_cast<int64_t>(P));
            write_u32(static_cast<uint32_t>(val >> 32));
            return {};
        }
        default:
            return make_error(KfdErrc::RelocationUnsupported, 0, "Unsupported EM_AMDGPU relocation");
    }
}

// Enforce RX 7800 XT zero-scratch & 64 KiB LDS gate directly on kernel descriptor
inline Result<void> validate_gfx1101_descriptor(const AmdhsaKernelDescriptor& kd,
                                                uint32_t dynamic_lds_bytes = 0) noexcept {
    if (kd.private_segment_fixed_size != 0u) {
        return make_error(KfdErrc::ScratchNonZero, 0, "Kernel has non-zero scratch spill on gfx1101");
    }
    if (kd.group_segment_fixed_size + dynamic_lds_bytes > abi::kGfx1101LdsMaxBytes) {
        return make_error(KfdErrc::LdsExceeded, 0, "Kernel LDS exceeds 64 KiB on gfx1101");
    }
    return {};
}

} // namespace strata::kfd::elf
