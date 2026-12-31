#pragma once

#include "hsaco_elf_loader.hpp"
#include "kfd_driver.hpp"
#include "pm4_ib_engine.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <unordered_map>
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
        const char* compact=std::getenv("STRATA_KFD_COMPACT_KERNARGS");
        compact_records_=compact&&std::string_view(compact)=="1";
        reset();
        return {};
    }

    void destroy(KfdDriver& drv) noexcept {
        drv.free_buffer(buf_);
        reset();
    }

    void reset() noexcept {
        cursor_ = 0;
        mutable_next_ = recording_ = false;
        pending_.clear();
    }

    void set_compact_records(bool enabled) noexcept {compact_records_=enabled;}
    [[nodiscard]] uint64_t bytes_used() const noexcept{return cursor_;}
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
        const auto span_valid=[](const pm4::StaticIB* ib) {
            if(!ib||ib->failed||!ib->cpu_ptr||!ib->gpu_va||!ib->size_dw||ib->size_dw>ib->capacity_dw)
                return false;
            const uint64_t bytes=4ull*ib->capacity_dw;
            return bytes<=UINT64_MAX-ib->gpu_va&&bytes<=UINTPTR_MAX-reinterpret_cast<uintptr_t>(ib->cpu_ptr);
        };
        const auto overlap=[](uint64_t a,uint64_t na,uint64_t b,uint64_t nb) {
            return a<=b?b-a<na:a-b<nb;
        };
        for(auto it=slices.begin();it!=slices.end();++it) {
            const auto* ib=*it;
            if(!span_valid(ib)||(ib->gpu_va&63u))continue;
            const uint64_t limit=4ull*ib->capacity_dw;
            bool aliases=false;
            // Unbuilt views can alias an active stream (hot PF64 vs the
            // unused PF256 view). They must never become storage at offset 0.
            // For two live overlapping views, leave BOTH argument sets in GTT.
            for(auto jt=slices.begin();jt!=slices.end();++jt) {
                const auto* other=*jt;
                if(it==jt||!span_valid(other))continue;
                const uint64_t n=4ull*other->capacity_dw;
                if(overlap(ib->gpu_va,limit,other->gpu_va,n)||
                   overlap(reinterpret_cast<uintptr_t>(ib->cpu_ptr),limit,
                           reinterpret_cast<uintptr_t>(other->cpu_ptr),n)) {
                    aliases=true;break;
                }
            }
            if(aliases)continue;
            auto offset=abi::align_up(4ull*ib->size_dw,64ull);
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

    template<typename ExplicitArgsT=uint8_t>
    [[nodiscard]] uint8_t* peek_next_host_ptr() noexcept {
        // Taking a host pointer pins this dispatch in coherent GTT for
        // later updates. Prove the complete typed record fits before any
        // caller forms a pointer to its mutable fields.
        const auto off=abi::align_up(cursor_,64ull);
        if(!record_fits(off,record_bytes<ExplicitArgsT>()))return nullptr;
        mutable_next_=true;
        return static_cast<uint8_t*>(buf_.host_ptr)+off;
    }

    struct PackedArg {
        uint64_t gpu_va{0};
        const uint32_t* cpu_u32{nullptr};
        uint32_t static_bytes{0};
    };

    void record(const PackedArg& arg, uint32_t* payload, uint32_t abi_bytes) noexcept {
        if (!recording_ || !payload || !abi_bytes || abi_bytes > arg.static_bytes ||
            pending_.size()>=pending_.capacity())return;
        // The descriptor includes any implicit arguments used by the kernel.
        // Copy whole cache lines from the padded record, never part of a line.
        pending_.push_back({payload, arg.cpu_u32, uint32_t(abi::align_up(abi_bytes, 64ull))});
    }

    // Packs explicit kernargs + 8B-aligned 256B Cov5ImplicitArgs, returns 64B-aligned GPU VA.
    template <typename ExplicitArgsT>
    Result<PackedArg> pack(const ExplicitArgsT& explicit_args,
                           const elf::Cov5ImplicitArgs& implicit_args,
                           uint32_t descriptor_bytes=0) noexcept {
        constexpr uint64_t imp_off=abi::align_up(sizeof(ExplicitArgsT),8ull);
        constexpr uint64_t full_abi=imp_off+sizeof(elf::Cov5ImplicitArgs);
        if(descriptor_bytes>full_abi)
            return make_error(KfdErrc::ElfInvalid,0,"Kernarg descriptor exceeds argument ABI");
        // Default-off experiment: descriptors for hand-written kernels can
        // end at their explicit arguments. Keep full space for mutable
        // records (peek_next_host_ptr contract) and unknown descriptors.
        const bool compact=compact_records_&&!mutable_next_&&descriptor_bytes;
        const uint64_t end=compact?std::max<uint64_t>(sizeof(ExplicitArgsT),descriptor_bytes):full_abi;
        const uint64_t total=abi::align_up(end,64ull);
        const uint64_t off=abi::align_up(cursor_,64ull);
        if(!record_fits(off,total))
            return make_error(KfdErrc::VaArenaExhausted,0,"KernargArena exhausted");
        auto* dst=static_cast<uint8_t*>(buf_.host_ptr)+off;
        std::memcpy(dst,&explicit_args,sizeof(ExplicitArgsT));
        const auto pad_end=std::min(end,imp_off);
        if(pad_end>sizeof(ExplicitArgsT))
            std::memset(dst+sizeof(ExplicitArgsT),0,pad_end-sizeof(ExplicitArgsT));
        if(end>imp_off)
            std::memcpy(dst+imp_off,&implicit_args,end-imp_off);
        if(total>end)
            std::memset(dst+end,0,total-end);
        cursor_=off+total;
        return PackedArg{.gpu_va=buf_.gpu_va+off,
                         .cpu_u32=reinterpret_cast<const uint32_t*>(dst),
                         .static_bytes=std::exchange(mutable_next_,false)?0u:uint32_t(total)};
    }

private:
    template<class T> [[nodiscard]] static constexpr uint64_t record_bytes() noexcept {
        return abi::align_up(abi::align_up(sizeof(T),8ull)+sizeof(elf::Cov5ImplicitArgs),64ull);
    }
    [[nodiscard]] bool record_fits(uint64_t off,uint64_t bytes) const noexcept {
        return buf_.host_ptr&&buf_.gpu_va&&!(buf_.gpu_va&63u)&&off>=cursor_&&
            bytes<=UINT32_MAX&&off<=buf_.size&&bytes<=buf_.size-off&&
            buf_.gpu_va<=UINT64_MAX-off&&bytes<=UINT64_MAX-buf_.gpu_va-off;
    }
    struct Pending { uint32_t* payload; const uint32_t* source; uint32_t bytes; };
    std::vector<Pending> pending_;
    bool recording_{false}, mutable_next_{false},compact_records_{false};
    KfdBuffer buf_{};
    uint64_t  cursor_{0};
};

// The registry owns immutable symbol strings. Borrowed names point to
// kernel vector storage (stable when a module moves); first load wins,
// exactly as the old linear lookup. No allocations on exact lookup.
class ExactKernelIndex {
    std::unordered_map<std::string_view,const elf::ResolvedKernel*> by_name_;
    bool complete_=true;
public:
    void add(std::span<const elf::ResolvedKernel> ks) noexcept {
        if(!complete_)return;
        try {
            by_name_.reserve(by_name_.size()+ks.size());
            for (const auto& k:ks) by_name_.try_emplace(k.symbol,&k);
        } catch(...) {
            // Lookup acceleration is optional; memory pressure must not
            // prevent execution or change exact/substring precedence.
            by_name_.clear();complete_=false;
        }
    }
    void clear() noexcept {by_name_.clear();complete_=true;}
    [[nodiscard]] bool complete() const noexcept {return complete_;}
    [[nodiscard]] const elf::ResolvedKernel* find(std::string_view name) const noexcept {
        auto it=by_name_.find(name);
        return it==by_name_.end()?nullptr:it->second;
    }
};

// Multi-.hsaco registry & zero-HIP PM4 StaticIB kernel emitter for RX 7800 XT (gfx1101).
class HsacoRegistry {
public:
    HsacoRegistry()=default;
    HsacoRegistry(const HsacoRegistry&)=delete;
    HsacoRegistry& operator=(const HsacoRegistry&)=delete;
    struct LoadedModule {
        std::string               path;
        KfdBuffer                 code_buf{};
        elf::LoadedHsaco          image{};
        std::vector<elf::ResolvedKernel> kernels;
    };

    Result<size_t> load_file(KfdDriver& drv, const std::string& hsaco_path) {
        elf::MappedReadOnlyFile mapped;
        if (auto opened = mapped.open(hsaco_path); !opened) {
            return Unexpected(opened.error());
        }
        const auto elf_bytes = mapped.bytes();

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
            elf_bytes, *loaded, drv.topology().requires_rsrc1_priv_workaround(), /*collect_objects=*/false);
        if (!kernels) {
            drv.free_buffer(code_buf);
            return Unexpected(kernels.error());
        }

        const size_t n = kernels->size();
        modules_.push_back(LoadedModule{
            .path     = hsaco_path,
            .code_buf = code_buf,
            .image    = std::move(*loaded),
            .kernels  = std::move(*kernels),
        });
        exact_.add(modules_.back().kernels);
        return n;
    }

    void destroy(KfdDriver& drv) noexcept {
        exact_.clear();
        for (auto& m : modules_) {
            drv.free_buffer(m.code_buf);
        }
        modules_.clear();
    }

    // A native capability manifest must bind a descriptor to the named
    // module, not accidentally choose a differently formatted kernel from
    // a previously loaded code object. Only the legacy mangled symbol
    // case may request a UNIQUE substring match.
    [[nodiscard]] static const elf::ResolvedKernel* find_module_kernel(
            std::span<const LoadedModule> modules,std::string_view basename,
            std::string_view pattern,bool allow_legacy_substring=false) noexcept {
        if(basename.empty()||pattern.empty())return nullptr;
        const LoadedModule* module=nullptr;
        for(const auto& m:modules) {
            std::string_view path=m.path;
            const auto slash=path.rfind('/');
            if(slash!=std::string_view::npos)path.remove_prefix(slash+1);
            if(path!=basename)continue;
            if(module)return nullptr;
            module=&m;
        }
        if(!module)return nullptr;
        const elf::ResolvedKernel* exact=nullptr;
        const elf::ResolvedKernel* legacy=nullptr;
        bool ambiguous_legacy=false;
        for(const auto& k:module->kernels) {
            std::string_view symbol=k.symbol;
            if(symbol==pattern||(symbol.ends_with(".kd")&&symbol.substr(0,symbol.size()-3)==pattern)) {
                if(exact)return nullptr;
                exact=&k;
            }else if(allow_legacy_substring&&symbol.find(pattern)!=std::string_view::npos) {
                if(legacy)ambiguous_legacy=true;
                legacy=&k;
            }
        }
        return exact?exact:ambiguous_legacy?nullptr:legacy;
    }
    [[nodiscard]] const elf::ResolvedKernel* find_in_module(std::string_view basename,
            std::string_view pattern,bool allow_legacy_substring=false) const noexcept {
        return find_module_kernel(modules_,basename,pattern,allow_legacy_substring);
    }

    // Legacy lookup: exact match or first substring (preserve existing order).
    [[nodiscard]] const elf::ResolvedKernel* find(std::string_view pattern) const noexcept {
        if (const auto* k=exact_.find(pattern)) return k;
        if(!exact_.complete()) {
            for (const auto& m : modules_)
                for (const auto& k : m.kernels)
                    if(k.symbol==pattern)return &k;
        }
        for (const auto& m : modules_) {
            for (const auto& k : m.kernels) {
                if (k.symbol.find(pattern) != std::string::npos) return &k;
            }
        }
        return nullptr;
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
        // Validate the whole dispatch before consuming arena bytes or writing
        // any PM4 packets. Native gfx1101 only supports this Wave32 ABI.
        if(!rk.entry_va||(rk.entry_va&255u)||!rk.wave32)
            return make_error(KfdErrc::ElfInvalid,0,"Invalid gfx1101 Wave32 ISA entry");
        if(!gx||!gy||!gz||!bx||!by||!bz||bx>1024||by>1024||bz>1024||
           uint64_t(bx)*by*bz>1024)
            return make_error(KfdErrc::ElfInvalid,0,"Invalid kernel grid/workgroup geometry");
        constexpr uint64_t explicit_end=abi::align_up(sizeof(ExplicitArgsT),8ull);
        constexpr uint64_t max_abi=explicit_end+sizeof(elf::Cov5ImplicitArgs);
        const uint32_t preload_len=rk.kernarg_preload&0x1Fu;
        const uint32_t preload_off=(rk.kernarg_preload>>5)&0x1Fu;
        const uint32_t pointer_sgprs=(rk.kernel_code_properties&(1u<<3))?2u:0u;
        const uint32_t total_sgprs=pointer_sgprs+preload_len;
        // Explicit and implicit args form one kernel ABI, not arbitrary
        // storage. Only the kernarg pointer and bounded preload words are
        // encoded here; other SGPR inputs would need a different emitter.
        if(rk.kernarg_size>max_abi||(rk.kernel_code_properties&0x77u)||
           (rk.kernarg_preload&~0x3ffu)||total_sgprs>16u||
           (preload_len&&4u*(preload_off+preload_len)>rk.kernarg_size))
            return make_error(KfdErrc::ElfInvalid,0,"Unsupported or out-of-range kernarg SGPR ABI");
        if(!ib.can_emit_dispatch(total_sgprs))
            return make_error(KfdErrc::RingOverflow,0,"PM4 IB has insufficient capacity for kernel dispatch");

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

        auto packed=arena.pack(explicit_args,imp,rk.kernarg_size);
        if (!packed) return Unexpected(packed.error());

        uint32_t sgprs[16]{};
        uint32_t n_sgpr = 0;
        if (rk.kernel_code_properties & (1u << 3)) {
            sgprs[n_sgpr++] = static_cast<uint32_t>(packed->gpu_va);
            sgprs[n_sgpr++] = static_cast<uint32_t>(packed->gpu_va >> 32);
        }
        for (uint32_t i = 0; i < preload_len; ++i) {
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
        if(ib.failed)return make_error(KfdErrc::RingOverflow,0,"PM4 dispatch emission failed");
        if (rk.kernel_code_properties & (1u << 3)) arena.record(*packed, payload, rk.kernarg_size);
        return {};
    }

private:
    std::vector<LoadedModule> modules_;
    ExactKernelIndex exact_;
};

} // namespace strata::kfd
