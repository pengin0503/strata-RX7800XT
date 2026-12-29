#pragma once

#include "kfd_error.hpp"
#include "kfd_ioctl_abi.hpp"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <elf.h>
#include <fstream>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifndef EM_AMDGPU
#define EM_AMDGPU 224
#endif

namespace strata::kfd::elf {

inline constexpr std::size_t kIsaEntryAlign         = 256u;
inline constexpr std::size_t kGfx11PrefetchAlign    = 128u;
inline constexpr std::size_t kGfx11CodeEndTailBytes = 384u; // GFX11 INITIAL_INST_PREFETCH=3

// Read-only file mapping for .hsaco ELF parsing. The loader copies PT_LOAD
// segments into executable VRAM and the resolver copies symbol/object names;
// mapping the file avoids one full heap read copy of every kernel binary.
class MappedReadOnlyFile {
public:
    MappedReadOnlyFile() = default;
    ~MappedReadOnlyFile() { close(); }

    MappedReadOnlyFile(const MappedReadOnlyFile&) = delete;
    MappedReadOnlyFile& operator=(const MappedReadOnlyFile&) = delete;

    [[nodiscard]] Result<void> open(const std::string& path) {
        close();
#if defined(__unix__) || defined(__APPLE__)
        int fd = -1;
        do {
            fd = ::open(path.c_str(), O_RDONLY
#ifdef O_CLOEXEC
                        | O_CLOEXEC
#endif
            );
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            return make_error(KfdErrc::OpenFailed, errno,
                              "Failed to open .hsaco: " + path);
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int err = errno;
            ::close(fd);
            return make_error(KfdErrc::OpenFailed, err,
                              "Failed to stat .hsaco: " + path);
        }
        if (!S_ISREG(st.st_mode) || st.st_size <= 0 ||
            static_cast<uint64_t>(st.st_size) >
                static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            ::close(fd);
            return make_error(KfdErrc::ElfInvalid, 0,
                              "Empty or non-regular .hsaco file: " + path);
        }
        const size_t size = static_cast<size_t>(st.st_size);
        void* ptr = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        const int map_err = errno;
        ::close(fd);
        if (ptr == MAP_FAILED) {
            return make_error(KfdErrc::MmapFailed, map_err,
                              "Failed to mmap .hsaco: " + path);
        }
#if defined(POSIX_MADV_SEQUENTIAL)
        (void)::posix_madvise(ptr, size, POSIX_MADV_SEQUENTIAL);
#endif
        mapped_ptr_ = static_cast<const uint8_t*>(ptr);
        mapped_size_ = size;
        return {};
#else
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            return make_error(KfdErrc::OpenFailed, errno,
                              "Failed to open .hsaco: " + path);
        }
        const auto end = ifs.tellg();
        if (end <= 0 || static_cast<uint64_t>(end) >
                            static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return make_error(KfdErrc::ElfInvalid, 0, "Empty .hsaco file: " + path);
        }
        const size_t size = static_cast<size_t>(end);
        owned_.resize(size);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(owned_.data()),
                      static_cast<std::streamsize>(size)) ||
            ifs.gcount() != static_cast<std::streamsize>(size)) {
            owned_.clear();
            return make_error(KfdErrc::ElfInvalid, errno, "Short read on .hsaco: " + path);
        }
        return {};
#endif
    }

    void close() noexcept {
#if defined(__unix__) || defined(__APPLE__)
        if (mapped_ptr_ != nullptr && mapped_size_ != 0) {
            ::munmap(const_cast<uint8_t*>(mapped_ptr_), mapped_size_);
        }
#endif
        mapped_ptr_ = nullptr;
        mapped_size_ = 0;
        owned_.clear();
    }

    [[nodiscard]] std::span<const uint8_t> bytes() const noexcept {
#if defined(__unix__) || defined(__APPLE__)
        return {mapped_ptr_, mapped_size_};
#else
        return owned_;
#endif
    }
    [[nodiscard]] size_t size() const noexcept { return bytes().size(); }

private:
    const uint8_t* mapped_ptr_{nullptr};
    size_t mapped_size_{0};
    std::vector<uint8_t> owned_;
};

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
    mutable std::vector<std::pair<std::string, uint64_t>> objects{};
};

// Loads all PT_LOAD segments into KFD EXECUTABLE memory with 256B ISA align + 384B prefetch tail.
// `memory_pre_zeroed` skips the image clear when the allocator already
// zeroed the whole aligned allocation (avoids clearing every .hsaco twice).
template <typename GpuAllocFn>
Result<LoadedHsaco> load_hsaco_pt_load(std::span<const uint8_t> elf_bytes, GpuAllocFn&& gpu_alloc,
                                       bool memory_pre_zeroed = false) {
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
    if (ehdr.e_phnum > 0 && ehdr.e_phentsize < sizeof(Elf64_Phdr)) {
        return make_error(KfdErrc::ElfInvalid, 0, "ELF64 e_phentsize too small");
    }
    for (uint16_t i = 0; i < ehdr.e_phnum; ++i) {
        const size_t stride = static_cast<size_t>(ehdr.e_phentsize);
        if (ehdr.e_phoff > elf_bytes.size() ||
            static_cast<size_t>(i) > (elf_bytes.size() - ehdr.e_phoff) / stride) {
            return make_error(KfdErrc::ElfInvalid, 0, "ELF64 program header out of bounds");
        }
        const size_t ph_off = static_cast<size_t>(ehdr.e_phoff) + static_cast<size_t>(i) * stride;
        if (sizeof(Elf64_Phdr) > elf_bytes.size() - ph_off) {
            return make_error(KfdErrc::ElfInvalid, 0, "ELF64 program header out of bounds");
        }
        Elf64_Phdr ph{};
        std::memcpy(&ph, elf_bytes.data() + ph_off, sizeof(ph));
        if (ph.p_type != PT_LOAD) continue;
        if (ph.p_filesz > ph.p_memsz || ph.p_vaddr > UINT64_MAX - ph.p_memsz) {
            return make_error(KfdErrc::ElfInvalid, 0, "PT_LOAD size/vaddr overflow");
        }
        const uint64_t seg_end = static_cast<uint64_t>(ph.p_vaddr) + static_cast<uint64_t>(ph.p_memsz);
        loads.push_back(ph);
        min_vaddr = std::min(min_vaddr, static_cast<uint64_t>(ph.p_vaddr));
        max_end   = std::max(max_end, seg_end);
        if (ph.p_flags & PF_X) {
            exec_end = std::max(exec_end, seg_end);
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

    if (!memory_pre_zeroed) std::memset(host_ptr, 0, alloc_size);
    for (const auto& ph : loads) {
        if (ph.p_offset > elf_bytes.size() || ph.p_filesz > elf_bytes.size() - ph.p_offset) {
            return make_error(KfdErrc::ElfInvalid, 0, "PT_LOAD segment exceeds ELF buffer");
        }
        if (ph.p_vaddr < min_vaddr) {
            return make_error(KfdErrc::ElfInvalid, 0, "PT_LOAD vaddr below min_vaddr");
        }
        const uint64_t dst_off = ph.p_vaddr - min_vaddr;
        if (dst_off > alloc_size || ph.p_filesz > alloc_size - dst_off) {
            return make_error(KfdErrc::ElfInvalid, 0, "PT_LOAD destination exceeds image");
        }
        std::memcpy(host_ptr + dst_off, elf_bytes.data() + ph.p_offset, ph.p_filesz);
    }

    return LoadedHsaco{
        .gpu_base_va = gpu_va,
        .load_bias   = gpu_va - min_vaddr,
        .alloc_size  = alloc_size,
        .host_ptr    = host_ptr,
        .min_vaddr   = min_vaddr,
        .objects     = {},
    };
}

inline Result<void> apply_rela_entry(const LoadedHsaco& img,
                                     const Elf64_Rela& rela,
                                     uint64_t sym_va) noexcept {
    const uint32_t type = ELF64_R_TYPE(rela.r_info);
    const uint64_t P    = img.load_bias + rela.r_offset;
    const uint64_t B    = img.load_bias;
    const int64_t  A    = rela.r_addend;

    if (rela.r_offset < img.min_vaddr) {
        return make_error(KfdErrc::RelocationUnsupported, 0, "Relocation offset below image base");
    }
    const uint64_t off_in_img = rela.r_offset - img.min_vaddr;
    const size_t width = (type == kR_AMDGPU_ABS64 || type == kR_AMDGPU_REL64 ||
                          type == kR_AMDGPU_RELATIVE64) ? 8u : 4u;
    if (off_in_img > img.alloc_size || width > img.alloc_size - off_in_img) {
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
    if (static_cast<uint64_t>(kd.group_segment_fixed_size) +
        static_cast<uint64_t>(dynamic_lds_bytes) > abi::kGfx1101LdsMaxBytes) {
        return make_error(KfdErrc::LdsExceeded, 0, "Kernel LDS exceeds 64 KiB on gfx1101");
    }
    return {};
}

struct ResolvedKernel {
    std::string            symbol;
    uint64_t               kd_va{0};
    uint64_t               entry_va{0};
    uint32_t               rsrc1{0};
    uint32_t               rsrc2{0};
    uint32_t               rsrc3{0};
    uint32_t               kernarg_size{0};
    uint32_t               group_segment_fixed_size{0};
    uint32_t               private_segment_fixed_size{0};
    uint16_t               kernel_code_properties{0};
    uint16_t               kernarg_preload{0};
    bool                   wave32{true};
};

// Apply all SHT_RELA relocations and resolve all *.kd AMDHSA kernel descriptors from an ELF64 .hsaco.
inline Result<std::vector<ResolvedKernel>> resolve_hsaco_kernels(
    std::span<const uint8_t> elf_bytes,
    const LoadedHsaco& img,
    bool apply_rsrc1_priv_wa = true) {
    if (elf_bytes.size() < sizeof(Elf64_Ehdr)) {
        return make_error(KfdErrc::ElfInvalid, 0, "ELF64 header truncated");
    }
    Elf64_Ehdr ehdr{};
    std::memcpy(&ehdr, elf_bytes.data(), sizeof(ehdr));
    if (ehdr.e_shoff == 0 || ehdr.e_shnum == 0 || ehdr.e_shentsize < sizeof(Elf64_Shdr)) {
        return make_error(KfdErrc::ElfInvalid, 0, "ELF64 section headers missing");
    }

    auto read_shdr = [&](uint32_t idx, Elf64_Shdr& out) -> bool {
        if (idx >= ehdr.e_shnum || ehdr.e_shoff > elf_bytes.size() || ehdr.e_shentsize < sizeof(Elf64_Shdr)) return false;
        const size_t stride = static_cast<size_t>(ehdr.e_shentsize);
        if (static_cast<size_t>(idx) > (elf_bytes.size() - ehdr.e_shoff) / stride) return false;
        const size_t off = static_cast<size_t>(ehdr.e_shoff) + static_cast<size_t>(idx) * stride;
        if (sizeof(Elf64_Shdr) > elf_bytes.size() - off) return false;
        std::memcpy(&out, elf_bytes.data() + off, sizeof(out));
        return true;
    };

    // 1. Apply SHT_RELA relocations (e.g., .rela.dyn)
    for (uint32_t i = 0; i < ehdr.e_shnum; ++i) {
        Elf64_Shdr sh{};
        if (!read_shdr(i, sh) || sh.sh_type != SHT_RELA || sh.sh_entsize < sizeof(Elf64_Rela)) continue;
        Elf64_Shdr sym_sh{};
        const bool has_syms = (sh.sh_link < ehdr.e_shnum) && read_shdr(sh.sh_link, sym_sh) &&
                              (sym_sh.sh_entsize >= sizeof(Elf64_Sym));
        const size_t n_rela = sh.sh_size / sh.sh_entsize;
        for (size_t r = 0; r < n_rela; ++r) {
            const size_t r_off = sh.sh_offset + r * sh.sh_entsize;
            if (r_off + sizeof(Elf64_Rela) > elf_bytes.size()) {
                return make_error(KfdErrc::ElfInvalid, 0, "SHT_RELA entry out of bounds");
            }
            Elf64_Rela rela{};
            std::memcpy(&rela, elf_bytes.data() + r_off, sizeof(rela));
            uint64_t sym_va = 0;
            const uint32_t sym_idx = static_cast<uint32_t>(ELF64_R_SYM(rela.r_info));
            if (sym_idx != 0 && has_syms) {
                const size_t s_off = sym_sh.sh_offset + static_cast<size_t>(sym_idx) * sym_sh.sh_entsize;
                if (s_off + sizeof(Elf64_Sym) <= elf_bytes.size()) {
                    Elf64_Sym sym{};
                    std::memcpy(&sym, elf_bytes.data() + s_off, sizeof(sym));
                    sym_va = img.load_bias + sym.st_value;
                }
            }
            auto ar = apply_rela_entry(img, rela, sym_va);
            if (!ar) return Unexpected(ar.error());
        }
    }

    // 2. Scan SHT_DYNSYM (preferred) or SHT_SYMTAB for *.kd symbols
    std::vector<ResolvedKernel> kernels;
    for (uint32_t target_type : {static_cast<uint32_t>(SHT_DYNSYM), static_cast<uint32_t>(SHT_SYMTAB)}) {
        if (!kernels.empty()) break;
        for (uint32_t i = 0; i < ehdr.e_shnum; ++i) {
            Elf64_Shdr sh{}, str_sh{};
            if (!read_shdr(i, sh) || sh.sh_type != target_type || sh.sh_entsize < sizeof(Elf64_Sym)) continue;
            if (!read_shdr(sh.sh_link, str_sh) ||
                str_sh.sh_offset > elf_bytes.size() ||
                str_sh.sh_size > elf_bytes.size() - str_sh.sh_offset) continue;
            const char* strtab = reinterpret_cast<const char*>(elf_bytes.data() + str_sh.sh_offset);
            const size_t n_syms = sh.sh_size / sh.sh_entsize;
            for (size_t s = 0; s < n_syms; ++s) {
                if (sh.sh_offset > elf_bytes.size() ||
                    s > (elf_bytes.size() - sh.sh_offset) / sh.sh_entsize) continue;
                const size_t s_off = static_cast<size_t>(sh.sh_offset) + s * static_cast<size_t>(sh.sh_entsize);
                if (sizeof(Elf64_Sym) > elf_bytes.size() - s_off) continue;
                Elf64_Sym sym{};
                std::memcpy(&sym, elf_bytes.data() + s_off, sizeof(sym));
                if (sym.st_name >= str_sh.sh_size) continue;
                const size_t max_len = static_cast<size_t>(str_sh.sh_size - sym.st_name);
                const char* raw_name = strtab + sym.st_name;
                const void* nul = std::memchr(raw_name, '\0', max_len);
                if (!nul) continue;
                const std::string_view name(raw_name, static_cast<size_t>(static_cast<const char*>(nul) - raw_name));
                if (name.size() < 3 || name.substr(name.size() - 3) != ".kd") {
                    if ((sym.st_info & 0xFu) == 1u /*STT_OBJECT*/ && sym.st_value >= img.min_vaddr) {
                        img.objects.emplace_back(std::string(name), img.load_bias + sym.st_value);
                    }
                    continue;
                }

                if (sym.st_value < img.min_vaddr) {
                    return make_error(KfdErrc::ElfInvalid, 0, "Kernel descriptor below loaded image base");
                }
                const uint64_t kd_off = sym.st_value - img.min_vaddr;
                if (kd_off > img.alloc_size || sizeof(AmdhsaKernelDescriptor) > img.alloc_size - kd_off) {
                    return make_error(KfdErrc::ElfInvalid, 0, "Kernel descriptor out of loaded image bounds");
                }
                AmdhsaKernelDescriptor kd{};
                std::memcpy(&kd, img.host_ptr + kd_off, sizeof(kd));
                // Note: 0-scratch gate is enforced per-dispatched kernel in HsacoRegistry::emit_kernel
                // so a multi-kernel .hsaco containing unused legacy kernels can still load cleanly.
                if (kd.group_segment_fixed_size > abi::kGfx1101LdsMaxBytes) {
                    return make_error(KfdErrc::LdsExceeded, 0, "Kernel static LDS exceeds 64 KiB on gfx1101");
                }

                const uint64_t kd_va = img.load_bias + sym.st_value;
                const uint64_t entry_va = static_cast<uint64_t>(
                    static_cast<int64_t>(kd_va) + kd.kernel_code_entry_byte_offset);
                if ((entry_va & (kIsaEntryAlign - 1u)) != 0) {
                    return make_error(KfdErrc::ElfInvalid, 0, "Resolved ISA entry_va not 256B aligned");
                }
                const uint32_t rsrc1 = kd.compute_pgm_rsrc1 | (apply_rsrc1_priv_wa ? (1u << 20) : 0u);
                // bit 10 of kernel_code_properties: ENABLE_WAVEFRONT_SIZE32
                const bool wave32 = (kd.kernel_code_properties & (1u << 10)) != 0u;
                kernels.push_back(ResolvedKernel{
                    .symbol                     = std::string(name),
                    .kd_va                      = kd_va,
                    .entry_va                   = entry_va,
                    .rsrc1                      = rsrc1,
                    .rsrc2                      = kd.compute_pgm_rsrc2,
                    .rsrc3                      = kd.compute_pgm_rsrc3,
                    .kernarg_size               = kd.kernarg_size,
                    .group_segment_fixed_size   = kd.group_segment_fixed_size,
                    .private_segment_fixed_size = kd.private_segment_fixed_size,
                    .kernel_code_properties     = kd.kernel_code_properties,
                    .kernarg_preload            = kd.kernarg_preload,
                    .wave32                     = wave32,
                });
            }
        }
    }
    return kernels;
}

} // namespace strata::kfd::elf
