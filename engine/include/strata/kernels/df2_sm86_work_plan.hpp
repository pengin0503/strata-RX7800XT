#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "strata/kernels/dflash2.hpp"
#include "strata/artifact/gguf_block_geometry.hpp"
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DF2_WORK_HD __host__ __device__
#else
#define STRATA_DF2_WORK_HD
#endif

namespace strata::kernels {

// Eight physical block rows are required by existing Q/K/V and GEMM
// layout. Only dead final-layer outputs and repeated mask RMS are optional.
struct Df2Sm86WorkPlan {
    bool mask_reuse{};
    int selector_offset{};
    int terminal_live{8}, terminal_begin{}, terminal_rows{8};

    static constexpr Df2Sm86WorkPlan make(int width, int selector_width, int drafts,
                    bool causal, bool masks, bool selector, bool terminal) noexcept {
        Df2Sm86WorkPlan p{};
        const bool supported=width>0 && width<=3072 && width%512==0 &&
                             drafts>0 && drafts<=7;
        if (!supported) return p;
        p.mask_reuse=masks;
        if (selector && selector_width==width) p.selector_offset=width;
        if (terminal && causal && drafts<7) {
            p.terminal_live=drafts+1;
            p.terminal_begin=1;
            p.terminal_rows=drafts;
        }
        return p;
    }
};

// Preserve destination slots [0,live_context) and [8,16). The other
// context slots have no consumers in this draft launch.
STRATA_DF2_WORK_HD constexpr int df2_sm86_rope_slot(int block, int live_context) noexcept {
    return block<live_context ? block : 8+block-live_context;
}

// Empty attention chunks used to publish -Inf maxima. Both producers and
// consumers now derive the exact same live prefix from immutable launch metadata.
STRATA_DF2_WORK_HD constexpr int df2_live_attention_chunks(int anchor, int window) noexcept {
    if (window<=0) return 0;
    const int64_t nctx=anchor<window-1 ? anchor : window-1;
    const int64_t nkeys=nctx+kDf2Rows;
    if (nkeys<=0) return 0;
    const int64_t chunks=(nkeys+kDf2Chunk-1)/kDf2Chunk;
    return chunks<kDf2MaxChunks ? static_cast<int>(chunks) : kDf2MaxChunks;
}
// Each CTA owns four query heads and one K/V head, shared across as many
// query groups as the model specifies. Existing 32/8 is a special case.
STRATA_DF2_WORK_HD constexpr bool df2_tc_group_geometry(int nh, int nkv) noexcept {
    return nh>0 && nh%kDf2Gqa==0 && nkv>0 && nh/kDf2Gqa>=nkv &&
           (nh/kDf2Gqa)%nkv==0;
}
STRATA_DF2_WORK_HD constexpr int df2_tc_kv_head(int qgrp,int nh,int nkv) noexcept {
    return qgrp/((nh/kDf2Gqa)/nkv);
}
STRATA_DF2_WORK_HD constexpr int64_t df2_tc_query_head_index(int row,int qgrp,int head,int nh) noexcept {
    return int64_t{row}*nh+qgrp*kDf2Gqa+head;
}

// A packed ring is legal only with a pinned BF16 TC route. Never expose
// its smaller allocation to the legacy FP32 attention fallback.
constexpr bool df2_bf16_ring_admitted(int major,int minor,int nh,int nkv,bool generic_tc,bool tc_enabled) noexcept {
    return major==8 && minor==6 && tc_enabled && df2_tc_group_geometry(nh,nkv) &&
           ((nh==32 && nkv==8) || generic_tc);
}
constexpr size_t df2_ring_plane_bytes(int slots,int heads,int dim,bool bf16) noexcept {
    return size_t(slots)*heads*dim*(bf16?2:4);
}
STRATA_DF2_WORK_HD constexpr size_t df2_ring_element(int head,int slot,int slots,int dim,int d) noexcept {
    return (size_t(head)*slots+slot)*dim+d;
}

// Draft head binding uses only formats with a native projection. Derive
// wire row widths using the canonical GGUF block contract, not caller guesses.
constexpr size_t df2_head_wire_row_bytes(uint32_t type,int width) noexcept {
    using strata::quant::Type;
    if(type!=static_cast<uint32_t>(Type::Q6_K) && type!=static_cast<uint32_t>(Type::Q8_0) &&
       type!=static_cast<uint32_t>(Type::BF16)) return 0;
    int count=0,bytes=0;
    return width>0 && strata::block_geometry(type,count,bytes) && width%count==0 ?
           size_t(width/count)*bytes : 0;
}
constexpr size_t df2_q6_head_stage_blocks(size_t blocks,bool bounded) noexcept {
    constexpr size_t cap=(4u<<20)/210u;
    return bounded && blocks>cap?cap:blocks;
}

enum class Df2VocabMap { invalid, identity, explicit_ids };
inline Df2VocabMap df2_vocab_map(int64_t n,int64_t vocab,const int32_t* ids) noexcept {
    if(n<=0 || vocab<=0 || (!ids && n>vocab)) return Df2VocabMap::invalid;
    bool identity=true;
    if(ids)for(int64_t i=0;i<n;++i) {
        if(ids[i]<0 || ids[i]>=vocab)return Df2VocabMap::invalid;
        identity &= ids[i]==i;
    }
    return identity?Df2VocabMap::identity:Df2VocabMap::explicit_ids;
}
inline bool df2_head_mapping_admitted(int64_t rows,int64_t vocab,const int32_t* ids) noexcept {
    return df2_vocab_map(rows,vocab,ids)!=Df2VocabMap::invalid;
}
constexpr bool df2_head_uncharge(uint64_t& total,uint64_t& owned) noexcept {
    if(owned>total) return false;
    total-=owned;
    owned=0;
    return true;
}

// The Q4_0/Q8_0 Tile8 repackers restart at row zero for each chunk; only
// whole groups of eight rows are independent. Plane offsets retain global
// row order and the original full-matrix scale-plane base.
struct Df2PackTilePlan {
    int chunk_rows{}, cols{};
    size_t row_bytes{};
    bool q4{};
    static constexpr Df2PackTilePlan make(int64_t rows,int64_t cols,uint64_t bytes,bool q4,size_t cap) noexcept {
        if(rows<=0 || rows%8 || rows>INT32_MAX || cols<=0 || cols%512 || cols>INT32_MAX) return {};
        int width=0,block=0;
        const uint32_t type=static_cast<uint32_t>(q4?strata::quant::Type::Q4_0:strata::quant::Type::Q8_0);
        if(!strata::block_geometry(type,width,block))return {};
        const size_t row=size_t(cols/width)*block;
        if(uint64_t(rows)>SIZE_MAX/row || size_t(rows)*row!=bytes) return {};
        const size_t groups=cap/(row*8);
        if(!groups)return {};
        const int chunk=groups>=size_t(rows/8)?int(rows):int(groups*8);
        return {chunk,int(cols),row,q4};
    }
    constexpr size_t quant_offset(int64_t first) const noexcept {return size_t(first)*cols/(q4?2:1);}
    constexpr size_t scale_offset(int64_t first) const noexcept {return size_t(first)*(cols/32)*2;}
};

// Two pinned/device transfer slots. A reused slot needs both host DMA
// completion and the previous device quantizer's consume event.
struct Df2ContextSlot {
    int slot;
    bool reused;
    constexpr explicit Df2ContextSlot(int tile) noexcept : slot(tile&1),reused(tile>=2) {}
};

} // namespace strata::kernels
#undef STRATA_DF2_WORK_HD
