#pragma once
// SPDX-License-Identifier: MIT
#include "strata/artifact/gguf_block_geometry.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_sm86_work_plan.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

namespace strata::core {
// The graph uses signed 32-bit context and block positions, including all
// eight physical block rows even when fewer drafts are returned. Check before
// narrowing or computing pos0 + it*n_new on the host.
constexpr bool df2_cuda_draft_span_valid(int64_t pos0, int32_t n_new, int32_t iters) noexcept {
    return pos0 >= 0 && pos0 <= INT32_MAX-7 && n_new >= 1 && n_new <= 8 &&
           iters >= 1 && int64_t(n_new)*iters <= int64_t(INT32_MAX)-7-pos0;
}
constexpr bool df2_cuda_anchor_valid(int32_t anchor, int64_t vocab) noexcept {
    return anchor >= 0 && int64_t(anchor) < vocab;
}
// Never evaluate signed epoch + 1 at INT32_MAX (undefined behaviour). A wrap
// to 1 requires clearing ring tags before any subsequent KV publication.
constexpr int32_t df2_cuda_epoch_next(int32_t epoch) noexcept {
    return epoch <= 0 || epoch == INT32_MAX ? 1 : epoch+1;
}
// The accepted window is 2048 keys. Keep sixteen extra physical slots so
// speculative publication does not evict committed keys after a rejection.
inline constexpr int kDf2CudaWindowRows = 2048;
inline constexpr int kDf2CudaRingSlots = kDf2CudaWindowRows + 16;

struct Df2CudaPackGeometry {
    int q_width{}, kv_width{}, tap_width{}, dyn_width{}, block_quant_width{}, context_quant_width{};
    constexpr bool valid() const noexcept { return q_width > 0; }
    static constexpr Df2CudaPackGeometry make(int N,int NH,int NKV,int HD,int I,int group,
                                               size_t taps,int window,int64_t vocab,bool allow_generic=false) noexcept {
        const bool measured=(N==2048 && NH==16 && NKV==2) || (N==2560 && NH==32 && NKV==8);
        // Actual tiled K=512 and RMS (3 x 1024) contract. Q/K normalization
        // uses CUDA grid.y=NH+NKV and attention schedules four query heads/CTA.
        const bool generic=allow_generic && N>0 && N<=3072 && N%512==0 &&
            strata::kernels::df2_tc_group_geometry(NH,NKV) && int64_t(NH)+NKV<=65535;
        if ((!measured && !generic) ||
            HD!=128 || I<=0 || I%512!=0 || I>INT32_MAX/8 ||
            group<=0 || N%group!=0 || taps==0 || taps>16 || window<=0 || window>kDf2CudaWindowRows ||
            vocab<=0 || vocab>INT32_MAX) return {};
        const int dyn=4*(N/group);
        if (dyn%16!=0) return {};
        const int q=NH*HD, kv=NKV*HD, tap=N*int(taps);
        return {q,kv,tap,dyn,std::max({N,q,I}),std::max(N,tap)};
    }
};

constexpr bool df2_cuda_pack_exact_bytes(int64_t rows,int64_t cols,uint64_t bytes,
                                         uint64_t width,uint64_t wire) noexcept {
    if (rows<=0 || cols<=0 || !width || !wire || uint64_t(cols)%width) return false;
    const auto blocks=uint64_t(cols)/width;
    if (blocks>UINT64_MAX/wire) return false;
    const auto row=blocks*wire;
    return uint64_t(rows)<=UINT64_MAX/row && uint64_t(rows)*row==bytes;
}
constexpr bool df2_cuda_pack_wire(int64_t rows,int64_t cols,uint64_t bytes,
                                  strata::quant::Type type) noexcept {
    int width=0,wire=0;
    return strata::block_geometry(static_cast<uint32_t>(type),width,wire) &&
           df2_cuda_pack_exact_bytes(rows,cols,bytes,width,wire);
}
constexpr bool df2_cuda_pack_matrix(std::string_view dtype,int64_t rows,int64_t cols,
                                    uint64_t bytes,int expected_rows,int expected_cols) noexcept {
    if (rows!=expected_rows || cols!=expected_cols || rows%16 || cols%512) return false;
    return dtype=="q4_0" ? df2_cuda_pack_wire(rows,cols,bytes,strata::quant::Type::Q4_0) :
           dtype=="q8_0" && df2_cuda_pack_wire(rows,cols,bytes,strata::quant::Type::Q8_0);
}
constexpr bool df2_cuda_pack_f32(std::string_view dtype,int64_t rows,int64_t cols,
                                 uint64_t bytes,uint64_t elements) noexcept {
    return dtype=="f32" && rows>0 && cols>0 && elements<=UINT64_MAX/4 &&
           uint64_t(rows)<=elements && uint64_t(cols)==elements/uint64_t(rows) &&
           elements%uint64_t(rows)==0 && bytes==elements*4;
}
constexpr bool df2_cuda_codebook(std::string_view dtype,int64_t rows,int64_t cols,
                                  uint64_t bytes,int64_t vocab) noexcept {
    if (rows<vocab || vocab<=0 || cols!=256) return false;
    return dtype=="q4_0" ? df2_cuda_pack_wire(rows,cols,bytes,strata::quant::Type::Q4_0) :
           dtype=="bf16" && df2_cuda_pack_wire(rows,cols,bytes,strata::quant::Type::BF16);
}
// Screened Q6_K still uses the exact planar rescore, not the full logits
// or the unscreened partial top-k scratch. Host 2-bit rows are independent,
// allowing optional bounded, identical row-major publication.
struct Df2CudaHeadWorkspace {
    static constexpr size_t drafts=strata::kernels::kDf2Rows-1;
    static constexpr size_t groups=2048/64;
    size_t vocab{},logits_elems{},topk_words{},screen_elems{},stage_rows{};
    struct Stage {size_t rows{},element_offset{},elements{};};
    constexpr bool valid() const noexcept {return vocab>0;}
    static constexpr Df2CudaHeadWorkspace make(int64_t vocab,bool screen,bool bounded) noexcept {
        if(vocab<=0||vocab>INT32_MAX||uint64_t(vocab)>SIZE_MAX/groups)return {};
        const size_t v=size_t(vocab);
        if(!screen)return {v,drafts*v,drafts*strata::kernels::kDf2TopBlocks*strata::kernels::kDf2TopK*2,0,0};
        return {v,0,0,v*groups,bounded?std::min(v,size_t(4096)):v};
    }
    constexpr Stage stage(size_t first) const noexcept {
        if(!stage_rows||first>=vocab)return {};
        const size_t n=std::min(stage_rows,vocab-first);
        return {n,first*groups,n*groups};
    }
};
// Existing byte payload: metadata, anchor and the live tap rows.
struct Df2RelayPacket {
    size_t anchor_offset{}, taps_offset{}, row_bytes{}, capacity{};
    static constexpr Df2RelayPacket compute(size_t hidden, size_t taps, size_t max_rows) noexcept {
        constexpr auto max = std::numeric_limits<size_t>::max();
        constexpr size_t meta = 32*sizeof(int32_t);
        if (!hidden || hidden%4 || !taps || !max_rows || hidden>(max-meta)/sizeof(float)) return {};
        const size_t anchor=hidden*sizeof(float);
        if (taps>max/anchor) return {};
        const size_t row=anchor*taps, taps_offset=meta+anchor;
        if (max_rows>(max-taps_offset)/row) return {};
        return {meta,taps_offset,row,taps_offset+max_rows*row};
    }
    [[nodiscard]] constexpr size_t live_bytes(size_t rows) const noexcept {
        if (!row_bytes || !rows || rows>(capacity-taps_offset)/row_bytes) return 0;
        return taps_offset+rows*row_bytes;
    }
};
} // namespace strata::core
