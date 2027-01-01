#pragma once
// Experimental Glimmer port 46 (default OFF): pass the actually allocated Global KV
// byte count to the heterogeneous 2-GPU FFN split planner.
//
// Design: docs/research/RX7800XT_GLIMMER_PORTS_36_47.md#p46
// Gates:  docs/research/RX7800XT_GLIMMER_PORTS_REVIEW_01_35.md#gates
// Host-only planner math / guard / validation. GPU speed and quality are NOT
// MEASURED; keep STRATA_KFD_HETERO_CODEC_KV_ESTIMATE opt-in OFF by default.
// Port 36's STRATA_KFD_ROTG4_FP16_BUDGET is untouched by this slice.

#include "kfd_global_kv_2bit.hpp"

#include <cstdint>
#include <limits>

namespace strata::kfd::hetero {

// Physical allocation contract: one shared FP16 BO (each K/V plane is
// aligned inside the BO), plus one optional compressed BO that already
// includes its own hot FP16 window. Neither BO owns the other's padding.
struct NativeKvOwners {
    uint64_t swa_payload{}, global_payload{}, swa_stride{}, global_stride{};
    uint64_t fp16_payload{}, codec_payload{}, fp16_physical{}, codec_physical{};
    bool valid{};
    constexpr uint64_t physical_bytes() const noexcept {return fp16_physical+codec_physical;}
    static constexpr NativeKvOwners make(uint32_t swa_layers,uint32_t global_layers,
            uint32_t swa_rows,uint32_t global_rows,uint32_t width,bool cold,
            uint64_t codec,uint64_t page) noexcept {
        NativeKvOwners p{};
        if(!width||!page||(page&(page-1))||cold!=(codec!=0))return p;
        auto plane=[&](uint32_t rows,uint32_t layers,uint64_t& payload,uint64_t& stride) {
            uint64_t e=uint64_t(rows)*width;
            if(e>(UINT64_MAX-255)/2)return false;
            payload=e*2;stride=(payload+255)&~uint64_t(255);
            const uint64_t planes=2ull*layers;
            if(planes && stride>(UINT64_MAX-p.fp16_payload)/planes)return false;
            p.fp16_payload+=planes*stride;return true;
        };
        if(!plane(swa_rows,swa_layers,p.swa_payload,p.swa_stride)||
           !plane(cold?0:global_rows,global_layers,p.global_payload,p.global_stride)||
           p.fp16_payload>UINT64_MAX-(page-1)||codec>UINT64_MAX-(page-1))return {};
        p.codec_payload=codec;
        p.fp16_physical=(p.fp16_payload+page-1)&~(page-1);
        p.codec_physical=(codec+page-1)&~(page-1);
        if(p.fp16_physical>UINT64_MAX-p.codec_physical)return {};
        p.valid=true;return p;
    }
};

// Historical Port46 counterfactuals retained only for regression comparisons.
// Pre-port46 startup estimate in strata_glimmer_kfd.cpp:
//   cold ? RotG4KvLayout::bytes_for(ctx)
//        : 13 * 2 * glob_fp16_cap * kv_width * sizeof(uint16_t)
// Returns 0 for ctx > RotG4KvLayout::kMaxCtx even when a valid codec exists.
[[nodiscard]] constexpr uint64_t legacy_est_glob_kv_bytes(
    uint32_t ctx, bool cold, uint32_t glob_fp16_cap, uint32_t kv_width) noexcept {
    using kv2bit::OskarKivi2BitConfig;
    using kv2bit::RotG4KvLayout;
    constexpr uint64_t elems_to_bytes=uint64_t{OskarKivi2BitConfig::kNumGlobalLayers}*2ull*sizeof(uint16_t);
    const uint64_t elements=uint64_t{glob_fp16_cap}*kv_width;
    return cold?RotG4KvLayout::bytes_for(ctx):
        elements>UINT64_MAX/elems_to_bytes?UINT64_MAX:elements*elems_to_bytes;
}

// Exact FP16 Global KV allocation: 13 global layers x (K,V), each plane rounded
// up to 256 B, matching strata_glimmer_kfd.cpp's per-plane align_up().
[[nodiscard]] constexpr uint64_t actual_fp16_glob_kv_bytes(
    uint32_t glob_fp16_cap, uint32_t kv_width, uint32_t align_bytes = 256u) noexcept {
    using kv2bit::OskarKivi2BitConfig;
    constexpr uint64_t max=std::numeric_limits<uint64_t>::max();
    constexpr uint64_t planes=uint64_t{OskarKivi2BitConfig::kNumGlobalLayers}*2;
    const uint64_t elements=uint64_t{glob_fp16_cap}*kv_width;
    if(elements>max/sizeof(uint16_t))return max;
    const uint64_t plane=elements*sizeof(uint16_t);
    const uint64_t rem=align_bytes?plane%align_bytes:0;
    const uint64_t pad=rem?align_bytes-rem:0;
    if(plane>max-pad || plane+pad>max/planes)return max;
    return planes*(plane+pad);
}

// Slab bytes ultimately allocated by GlobalKv2BitSlabSpec / codec_slab_bytes()
// for the codec already selected by the startup path.
[[nodiscard]] constexpr uint64_t selected_codec_slab_bytes(uint32_t ctx, bool use_rotg4) noexcept {
    return use_rotg4 ? kv2bit::RotG4KvLayout::bytes_for(ctx)
                     : kv2bit::GlobalKvPool2BitLayout::bytes_for(ctx);
}

// Same headless/global-slab budget as GlobalKv2BitSlabSpec.
[[nodiscard]] constexpr bool fits_global_kv_slab_budget(
    uint64_t slab_bytes, uint64_t vram_cap_bytes) noexcept {
    using kv2bit::OskarKivi2BitConfig;
    constexpr uint64_t kFixed   = uint64_t{OskarKivi2BitConfig::kFixedSubtotalMiB} << 20;
    constexpr uint64_t kSlabCap = uint64_t{OskarKivi2BitConfig::kGlobalKvCapMiB} << 20;
    return slab_bytes != 0ull && slab_bytes <= kSlabCap &&
           (kFixed + slab_bytes) <= vram_cap_bytes;
}

struct HeteroCodecKvEstimate {
    uint64_t bytes{0};                 // feed to compute_hetero_split_with_optional_head_screen()
    bool used_codec_bytes{false};      // opt-in ON and validated against the actual allocation
    bool rejected_codec_bytes{false};  // opt-in ON, but the selected compressed slab cannot be allocated
};

// Returns the Global KV byte count for the hetero FFN split planner. With opt_in
// OFF (default) this is bit-identical to the pre-port46 estimate. With opt_in ON,
// compressed runs use the selected codec's slab (rejecting 0 / over-budget slabs),
// and FP16 runs use the aligned FP16 rows actually allocated.
[[nodiscard]] constexpr HeteroCodecKvEstimate hetero_codec_kv_estimate(
    uint32_t ctx, bool cold, bool use_rotg4, uint32_t glob_fp16_cap, uint32_t kv_width,
    bool opt_in,
    uint64_t vram_cap_bytes = uint64_t{kv2bit::OskarKivi2BitConfig::kHeadlessVramMiB} << 20) noexcept {
    const uint64_t legacy = legacy_est_glob_kv_bytes(ctx, cold, glob_fp16_cap, kv_width);
    if (!opt_in) return {legacy, false, false};
    if (!cold) {
        const uint64_t bytes=actual_fp16_glob_kv_bytes(glob_fp16_cap,kv_width);
        return {bytes,bytes!=UINT64_MAX,bytes==UINT64_MAX};
    }
    const uint64_t slab = selected_codec_slab_bytes(ctx, use_rotg4);
    if (!fits_global_kv_slab_budget(slab, vram_cap_bytes)) {
        return {legacy, false, true};
    }
    return {slab, true, false};
}

} // namespace strata::kfd::hetero
