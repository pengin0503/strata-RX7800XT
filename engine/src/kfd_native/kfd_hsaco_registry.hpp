#pragma once

#include "hsaco_elf_loader.hpp"
#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::kfd {

// Stage COv5 kernargs in coherent GTT. At startup, immutable records
// can move into unused VRAM after the last PM4 packet of finalized IBs.
class KernargArena {
public:
    Result<void> init(auto& drv, uint64_t bytes = 4ull << 20,
                      MemoryDomain domain = MemoryDomain::GttCoherent,
                      bool zero_init = true) {
        if constexpr (requires {
                          drv.alloc_buffer(domain, bytes, true, abi::kGpuPageSize,
                                           false, false);
                      }) {
            auto b = drv.alloc_buffer(domain, bytes, /*cpu_map=*/true,
                                      abi::kGpuPageSize, /*executable=*/false,
                                      zero_init);
            if (!b) return Unexpected(b.error());
            buf_ = *b;
        } else {
            auto b = drv.alloc_buffer(domain, bytes, /*cpu_map=*/true);
            if (!b) return Unexpected(b.error());
            buf_ = *b;
        }
        cursor_ = 0;
        return {};
    }

    void destroy(KfdDriver& drv) noexcept {
        drv.free_buffer(buf_);
        cursor_ = 0;
    }

    void reset() noexcept {
        cursor_ = 0;
        mutable_next_ = recording_ = false;
        pending_.clear();
    }

    void begin_static() {
        // Every packed record includes 256 implicit bytes. Preallocate so
        // recording in the noexcept emission path cannot grow the vector.
        pending_.reserve(buf_.size / sizeof(elf::Cov5ImplicitArgs));
        recording_ = true;
    }

    struct Placement { size_t placed{}, eligible{}, bytes{}; };

    // Only pass distinct VRAM slices after the full streams (including any
    // prefixes used for shortened launches) have been finalized. Never grow
    // size_dw: neither padding nor argument data is executable.
    [[nodiscard]] Placement finish_static(std::initializer_list<const pm4::StaticIB*> slices) noexcept {
        Placement result{0, pending_.size(), 0};
        for (const auto* ib : slices) {
            if (!ib || !ib->cpu_ptr || (ib->gpu_va & 63u)) continue;
            auto offset = abi::align_up(4ull * ib->size_dw, 64ull);
            const uint64_t limit = 4ull * ib->capacity_dw;
            while (result.placed < pending_.size()) {
                const auto& item = pending_[result.placed];
                if (offset + item.bytes > limit) break;
                std::memcpy(ib->cpu_ptr + offset / 4, item.source, item.bytes);
                const auto addr = ib->gpu_va + offset;
                std::memcpy(item.payload, &addr, sizeof(addr));
                offset += item.bytes;
                result.bytes += item.bytes;
                ++result.placed;
            }
        }
        // Retain the recording buffer capacity for the next begin_static().
        pending_.clear();
        recording_ = false;
        return result;
    }

    [[nodiscard]] uint8_t* peek_next_host_ptr() noexcept {
        // Taking a host pointer pins this dispatch in coherent GTT for
        // later updates (e.g. prompt position, LM input, cold block).
        mutable_next_ = true;
        return static_cast<uint8_t*>(buf_.host_ptr) + abi::align_up(cursor_, 64ull);
    }

    struct PackedArg {
        uint64_t gpu_va{0};
        const uint32_t* cpu_u32{nullptr};
        uint32_t static_bytes{0};
    };

    void record(const PackedArg& arg, uint32_t* payload, uint32_t abi_bytes) noexcept {
        if (!recording_ || !payload || !abi_bytes || abi_bytes > arg.static_bytes) return;
        // The descriptor includes any implicit arguments used by the kernel.
        // Copy whole cache lines from the padded record, never part of a line.
        pending_.push_back({payload, arg.cpu_u32, uint32_t(abi::align_up(abi_bytes, 64ull))});
    }

    // Packs explicit kernargs + 8B-aligned 256B Cov5ImplicitArgs, returns 64B-aligned GPU VA.
    template <typename ExplicitArgsT>
    Result<PackedArg> pack(const ExplicitArgsT& explicit_args,
                           const elf::Cov5ImplicitArgs& implicit_args) noexcept {
        const uint64_t imp_off = abi::align_up(sizeof(ExplicitArgsT), 8ull);
        const uint64_t total   = abi::align_up(imp_off + sizeof(elf::Cov5ImplicitArgs), 64ull);
        const uint64_t off     = abi::align_up(cursor_, 64ull);
        if (off + total > buf_.size) {
            return make_error(KfdErrc::VaArenaExhausted, 0, "KernargArena exhausted");
        }
        auto* dst = static_cast<uint8_t*>(buf_.host_ptr) + off;
        std::memcpy(dst, &explicit_args, sizeof(ExplicitArgsT));
        if (imp_off > sizeof(ExplicitArgsT)) {
            std::memset(dst + sizeof(ExplicitArgsT), 0, imp_off - sizeof(ExplicitArgsT));
        }
        std::memcpy(dst + imp_off, &implicit_args, sizeof(elf::Cov5ImplicitArgs));
        const uint64_t end_off = imp_off + sizeof(elf::Cov5ImplicitArgs);
        if (total > end_off) {
            std::memset(dst + end_off, 0, total - end_off);
        }
        cursor_ = off + total;
        return PackedArg{
            .gpu_va  = buf_.gpu_va + off,
            .cpu_u32 = reinterpret_cast<const uint32_t*>(dst),
            .static_bytes = std::exchange(mutable_next_, false) ? 0u : uint32_t(total),
        };
    }

private:
    struct Pending { uint32_t* payload; const uint32_t* source; uint32_t bytes; };
    std::vector<Pending> pending_;
    bool recording_{false}, mutable_next_{false};
    KfdBuffer buf_{};
    uint64_t  cursor_{0};
};

// Multi-.hsaco registry & zero-HIP PM4 StaticIB kernel emitter for RX 7800 XT (gfx1101).
class HsacoRegistry {
public:
    struct LoadedModule {
        std::string               path;
        KfdBuffer                 code_buf{};
        elf::LoadedHsaco          image{};
        std::vector<elf::ResolvedKernel> kernels;
    };

    Result<size_t> load_file(KfdDriver& drv, const std::string& hsaco_path) {
        std::ifstream ifs(hsaco_path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            return make_error(KfdErrc::OpenFailed, errno, "Failed to open .hsaco: " + hsaco_path);
        }
        const auto sz = ifs.tellg();
        if (sz <= 0) {
            return make_error(KfdErrc::ElfInvalid, 0, "Empty .hsaco file: " + hsaco_path);
        }
        std::vector<uint8_t> elf_bytes(static_cast<size_t>(sz));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(elf_bytes.data()), sz) || ifs.gcount() != sz) {
            return make_error(KfdErrc::ElfInvalid, errno, "Short read on .hsaco: " + hsaco_path);
        }

        KfdBuffer code_buf{};
        const bool skip_zero = skip_zero_alloc_enabled(std::getenv("STRATA_KFD_SKIP_ZERO_ALLOC"));
        auto loaded = elf::load_hsaco_pt_load(
            elf_bytes,
            [&](uint64_t alloc_sz, uint64_t align) -> std::pair<uint64_t, uint8_t*> {
                auto b = drv.alloc_buffer(MemoryDomain::ExecutableHsaco, alloc_sz, true, align, true,
                                          !skip_zero);
                if (!b) return {0ull, nullptr};
                code_buf = *b;
                return {code_buf.gpu_va, static_cast<uint8_t*>(code_buf.host_ptr)};
            },
            /*memory_pre_zeroed=*/!skip_zero);
        if (!loaded) {
            if (code_buf.gpu_va != 0ull) drv.free_buffer(code_buf);
            return Unexpected(loaded.error());
        }

        auto kernels = elf::resolve_hsaco_kernels(
            elf_bytes, *loaded, drv.topology().requires_rsrc1_priv_workaround());
        if (!kernels) {
            drv.free_buffer(code_buf);
            return Unexpected(kernels.error());
        }

        const size_t n = kernels->size();
        modules_.push_back(LoadedModule{
            .path     = hsaco_path,
            .code_buf = code_buf,
            .image    = *loaded,
            .kernels  = std::move(*kernels),
        });
        return n;
    }

    void destroy(KfdDriver& drv) noexcept {
        for (auto& m : modules_) {
            drv.free_buffer(m.code_buf);
        }
        modules_.clear();
    }

    // Exact match or unique substring match (e.g. "rmsnorm_q8_1_kernel")
    [[nodiscard]] const elf::ResolvedKernel* find(std::string_view pattern) const noexcept {
        for (const auto& m : modules_) {
            for (const auto& k : m.kernels) {
                if (k.symbol == pattern) return &k;
            }
        }
        for (const auto& m : modules_) {
            for (const auto& k : m.kernels) {
                if (k.symbol.find(pattern) != std::string::npos) return &k;
            }
        }
        return nullptr;
    }

    [[nodiscard]] uint64_t find_object_va(std::string_view substr) const noexcept {
        for (const auto& m : modules_) {
            for (const auto& [name, va] : m.image.objects) {
                if (name.find(substr) != std::string::npos) return va;
            }
        }
        return 0ull;
    }

    // Packs explicit + COv5 implicit args and emits PM4 dispatch into a StaticIB.
    template <typename ExplicitArgsT>
    static Result<void> emit_kernel(pm4::StaticIB& ib,
                                    KernargArena& arena,
                                    const KfdDriver& drv,
                                    const elf::ResolvedKernel& rk,
                                    uint32_t gx, uint32_t gy, uint32_t gz,
                                    uint32_t bx, uint32_t by, uint32_t bz,
                                    const ExplicitArgsT& explicit_args,
                                    uint32_t dynamic_lds_bytes = 0u) noexcept {
        if (rk.private_segment_fixed_size != 0u) {
            return make_error(KfdErrc::ScratchNonZero, 0, "Refusing to dispatch kernel with non-zero scratch spill");
        }
        if (static_cast<uint64_t>(rk.group_segment_fixed_size) + static_cast<uint64_t>(dynamic_lds_bytes) > abi::kGfx1101LdsMaxBytes) {
            return make_error(KfdErrc::LdsExceeded, 0, "Dynamic + static LDS exceeds 64 KiB");
        }
        elf::Cov5ImplicitArgs imp{};
        imp.block_count_x    = gx;
        imp.block_count_y    = gy;
        imp.block_count_z    = gz;
        imp.group_size_x     = static_cast<uint16_t>(bx);
        imp.group_size_y     = static_cast<uint16_t>(by);
        imp.group_size_z     = static_cast<uint16_t>(bz);
        imp.grid_dims        = (gz > 1u) ? 3u : ((gy > 1u) ? 2u : 1u);
        imp.dynamic_lds_size = dynamic_lds_bytes;
        imp.private_base     = static_cast<uint32_t>(drv.apertures().scratch_base >> 32);
        imp.shared_base      = static_cast<uint32_t>(drv.apertures().lds_base >> 32);

        auto packed = arena.pack(explicit_args, imp);
        if (!packed) return Unexpected(packed.error());

        uint32_t sgprs[34]{};
        uint32_t n_sgpr = 0;
        if (rk.kernel_code_properties & (1u << 3)) {
            sgprs[n_sgpr++] = static_cast<uint32_t>(packed->gpu_va);
            sgprs[n_sgpr++] = static_cast<uint32_t>(packed->gpu_va >> 32);
        }
        const uint32_t preload_len = rk.kernarg_preload & 0x1Fu;
        const uint32_t preload_off = (rk.kernarg_preload >> 5) & 0x1Fu;
        for (uint32_t i = 0; i < preload_len && n_sgpr < 34u; ++i) {
            sgprs[n_sgpr++] = packed->cpu_u32[preload_off + i];
        }

        uint32_t rsrc2 = rk.rsrc2;
        const uint32_t total_lds = rk.group_segment_fixed_size + dynamic_lds_bytes;
        if (total_lds > 0u) {
            const uint32_t lds_blocks = (total_lds + 511u) / 512u; // 512B granules on GFX11
            rsrc2 = (rsrc2 & ~(0x1FFu << 15)) | ((lds_blocks & 0x1FFu) << 15);
        }

        const pm4::KernelDispatchDesc kd{
            .entry_va   = rk.entry_va,
            .rsrc1      = rk.rsrc1,
            .rsrc2      = rsrc2,
            .rsrc3      = rk.rsrc3,
            .res_limits = 0u,
            .wave32     = rk.wave32,
        };
        auto* payload = ib.emit_dispatch(kd, gx, gy, gz, bx, by, bz, std::span<const uint32_t>(sgprs, n_sgpr));
        if (rk.kernel_code_properties & (1u << 3)) arena.record(*packed, payload, rk.kernarg_size);
        return {};
    }

private:
    std::vector<LoadedModule> modules_;
};

} // namespace strata::kfd
