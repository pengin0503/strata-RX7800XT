#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Independent SM86 adaptations of activation-sharing / async staging ideas.
#include "cuda_ffn_sm86.hpp"
#include "strata/quant/iq4nl_codebook.h"
#include <type_traits>
namespace strata::kfd::cuda_ffn {
[[nodiscard]] inline bool ampere_opt_in(const char* flag) noexcept {
    return flag && flag[0] == '1' && flag[1] == '\0';
}
[[nodiscard]] constexpr bool ampere_fuse_mixed_m1(bool enabled, int rows, uint32_t gate, uint32_t up) noexcept {
    return enabled && rows == 1 &&
           ffn_quant::format(gate).family == ffn_quant::Family::q45 &&
           ffn_quant::format(up).family == ffn_quant::Family::q45 &&
           (gate == kGgmlQ5K || up == kGgmlQ5K);
}
// Native FP16 MMA/scalar projections already support these three K formats.
// The Q6-involving pair reuses their exact accumulation and SiLU epilogue.
[[nodiscard]] constexpr bool ampere_fuse_q6_gu(bool enabled,uint32_t gate,uint32_t up) noexcept {
    const auto k_quant=[](uint32_t q) {
        const auto f=ffn_quant::format(q).family;
        return f==ffn_quant::Family::q45||f==ffn_quant::Family::q6;
    };
    return enabled&&(gate==kGgmlQ6K||up==kGgmlQ6K)&&k_quant(gate)&&k_quant(up);
}
// Physical block32 weights all use the identical FP16 input/staging
// contract and can share one fused gate/up activation tile.
#if defined(__CUDACC__)
__host__ __device__
#endif
[[nodiscard]] constexpr bool ampere_block32_type(uint32_t qt) noexcept {
    return qt==kGgmlQ8_0||qt==kGgmlQ4_0||qt==kGgmlIq4Nl||qt==kGgmlQ4_1;
}
// Single dispatch registry for scalar/MMA/paired GU/SMEM configuration.
// Unknown values never become a template fallback.
template<class Fn> constexpr bool visit_block32(uint32_t qt,Fn&& run) {
    switch(qt) {
        case kGgmlQ4_0:run(std::integral_constant<uint32_t,kGgmlQ4_0>{});return true;
        case kGgmlQ8_0:run(std::integral_constant<uint32_t,kGgmlQ8_0>{});return true;
        case kGgmlIq4Nl:run(std::integral_constant<uint32_t,kGgmlIq4Nl>{});return true;
        case kGgmlQ4_1:run(std::integral_constant<uint32_t,kGgmlQ4_1>{});return true;
        default:return false;
    }
}
[[nodiscard]] constexpr bool ampere_block32_pair(uint32_t gate,uint32_t up) noexcept {
    return ampere_block32_type(gate)&&ampere_block32_type(up);
}
[[nodiscard]] constexpr bool ampere_block32_m1_share_eligible(int m,uint32_t gate,uint32_t up) noexcept {
    return m==1&&ampere_block32_pair(gate,up);
}
[[nodiscard]] constexpr bool ampere_block32_mma_share_eligible(int m,uint32_t gate,uint32_t up) noexcept {
    // MT1 already has virtually all activation fragment loads CSE-ed by ptxas.
    return m>16&&m<=32&&ampere_block32_pair(gate,up);
}
// The same admission is used by dispatch, startup allocation and preflight.
// M=1 is the least capable row shape; if it fuses, all supported M fuse.
[[nodiscard]] constexpr bool ampere_needs_generic_gu(bool mixed_m1, int rows,
                                                       uint32_t gate, uint32_t up, bool q6_fuse=false) noexcept {
    if(ampere_fuse_q6_gu(q6_fuse,gate,up) || ampere_block32_pair(gate,up))return false;
    const auto g = ffn_quant::format(gate), u = ffn_quant::format(up);
    return !((g.uses_i8() && u.uses_i8()) ||
             (g.family == ffn_quant::Family::q45 && u.family == ffn_quant::Family::q45 &&
              (rows > 1 || (gate == kGgmlQ4K && up == kGgmlQ4K) ||
               ampere_fuse_mixed_m1(mixed_m1,rows,gate,up))));
}
// A 48-row tail needs three MMA tiles, not a padded fourth tile.
[[nodiscard]] constexpr int ampere_m_tiles(int rows,bool tail48) noexcept {
    return rows<=16?1:rows<=32?2:tail48&&rows<=48?3:4;
}
// Split host input and device input lifetimes in a two-slot asynchronous
// relay. Host staging is free once H2D completes, device input once GU
// completes; the disjoint output slot stays owned until D2H completes.
struct AmpereRelayReuse {
    bool reuse{}, early{};
    constexpr AmpereRelayReuse(int index,int chunks,bool opt_in) noexcept
        :reuse(index>=2),early(opt_in&&chunks>2){}
    template<class WaitDma,class WaitGuOnDevice,class WaitCompute>
    bool await_input(WaitDma dma,WaitGuOnDevice gu,WaitCompute full) const {
        return !reuse || (early ? dma()&&gu() : full());
    }
};
// Local receipt belongs to an actual launch or a graph's capture recipe.
// Capture itself is never a successful execution. Merge only after the
// output DMA/fence completes. Counts are independent of row/condition counts.
struct AmpereExecutionReceipt {
    bool active{};
    uint64_t mixed_selected{},mixed_eligible{},cp_selected{},cp_eligible{},q6_selected{},q6_eligible{},row_selected{},row_eligible{},graph_selected{},graph_eligible{},tail_selected{},tail_eligible{},
        block32_m1_selected{},block32_m1_eligible{},block32_mma_selected{},block32_mma_eligible{},
        early_input_selected{},early_input_eligible{};
    constexpr explicit AmpereExecutionReceipt(bool enabled=false) noexcept:active(enabled){}
    constexpr void note_mixed(bool eligible,bool selected) noexcept {
        if(active && eligible){++mixed_eligible;if(selected)++mixed_selected;}
    }
    constexpr void note_cp(bool eligible,bool selected) noexcept {
        if(active && eligible){++cp_eligible;if(selected)++cp_selected;}
    }
    constexpr void note_q6(bool eligible,bool selected) noexcept {
        if(active && eligible){++q6_eligible;if(selected)++q6_selected;}
    }
    constexpr void note_row(bool eligible,bool selected) noexcept {
        if(active && eligible){++row_eligible;if(selected)++row_selected;}
    }
    constexpr void note_graph(bool eligible,bool selected) noexcept {
        if(active && eligible){++graph_eligible;if(selected)++graph_selected;}
    }
    constexpr void note_tail(bool eligible,bool selected) noexcept {
        if(active && eligible){++tail_eligible;if(selected)++tail_selected;}
    }
    constexpr void note_block32_m1(bool eligible,bool selected) noexcept {
        if(active&&eligible){++block32_m1_eligible;if(selected)++block32_m1_selected;}
    }
    constexpr void note_block32_mma(bool eligible,bool selected) noexcept {
        if(active&&eligible){++block32_mma_eligible;if(selected)++block32_mma_selected;}
    }
    constexpr void note_early_input(bool eligible,bool selected) noexcept {
        if(active&&eligible){++early_input_eligible;if(selected)++early_input_selected;}
    }
    constexpr void add_if_complete(const AmpereExecutionReceipt& r,bool completed) noexcept {
        if(active && r.active && completed){mixed_selected+=r.mixed_selected;mixed_eligible+=r.mixed_eligible;
            cp_selected+=r.cp_selected;cp_eligible+=r.cp_eligible;
            q6_selected+=r.q6_selected;q6_eligible+=r.q6_eligible;
            row_selected+=r.row_selected;row_eligible+=r.row_eligible;
            graph_selected+=r.graph_selected;graph_eligible+=r.graph_eligible;
            tail_selected+=r.tail_selected;tail_eligible+=r.tail_eligible;
            block32_m1_selected+=r.block32_m1_selected;block32_m1_eligible+=r.block32_m1_eligible;
            block32_mma_selected+=r.block32_mma_selected;block32_mma_eligible+=r.block32_mma_eligible;
            early_input_selected+=r.early_input_selected;early_input_eligible+=r.early_input_eligible;}
    }
};
#if defined(__CUDACC__)
#define STRATA_AMPERE_HD __host__ __device__
#else
#define STRATA_AMPERE_HD
#endif
// 128 threads x four 16-byte vectors = one 16 x 256 half tile.
struct AmpereStageAddress {
    int row, column, shared_column;
    STRATA_AMPERE_HD constexpr AmpereStageAddress(int tid, int i) noexcept
        : row((tid+i*128)/32), column((tid+i*128)%32), shared_column(column^(row&7)) {}
    STRATA_AMPERE_HD constexpr int live_bytes(int rows) const noexcept { return row < rows ? 16 : 0; }
};
struct AmperePingPong {
    int current, next;
    bool has_next;
    STRATA_AMPERE_HD constexpr AmperePingPong(int k, int blocks) noexcept
        : current(k&1), next(current^1), has_next(k+1<blocks) {}
};
struct Block32Fragment {
    STRATA_AMPERE_HD static constexpr int column(int sub,int half,int k4,int i) noexcept {
        return sub*32+half*16+k4*2+(i>=2?8:0)+(i&1);
    }
    STRATA_AMPERE_HD static constexpr int c8(int sub,int half) noexcept {return sub*4+half*2;}
};
// Common 32-element wire tile: exact byte size, 8 output rows and
// 8 physical K subblocks. 16 B of per-subblock scales precede codes.
template<int PhysicalBytes>
struct Block32Tile8Base {
    static constexpr int physical_bytes=PhysicalBytes,subblock_bytes=8*physical_bytes,
        tile_bytes=8*subblock_bytes;
    static_assert(tile_bytes%16==0);
    STRATA_AMPERE_HD static constexpr size_t raw_offset(int row,int nb,int kb,int s) noexcept {
        return (static_cast<size_t>(row)*nb*8+kb*8+s)*physical_bytes;
    }
    STRATA_AMPERE_HD static constexpr int scale_offset(int s,int row) noexcept {
        return s*subblock_bytes+2*row;
    }
    STRATA_AMPERE_HD static constexpr bool finite_scale(uint16_t x) noexcept {
        return (x&0x7c00u)!=0x7c00u;
    }
    STRATA_AMPERE_HD static constexpr int code_index(int k4,int i) noexcept {
        return k4*2+(i>=2?8:0)+(i&1);
    }
};
// Q8: one lane word for each half16, containing four signed bytes.
struct Q8Tile8:Block32Tile8Base<34> {
    STRATA_AMPERE_HD static constexpr int word_offset(int s,int half,int lane) noexcept {
        return s*subblock_bytes+16+half*128+lane*4;
    }
    STRATA_AMPERE_HD static constexpr int code_index(int half,int k4,int i) noexcept {
        return half*16+Block32Tile8Base::code_index(k4,i);
    }
};
// Q4: one lane word includes both half16 sets via low/high nibbles.
// Four raw bytes retain canonical Q4_0 nibble order, no expansion.
struct Q4Tile8:Block32Tile8Base<18> {
    STRATA_AMPERE_HD static constexpr int word_offset(int s,int lane) noexcept {
        return s*subblock_bytes+16+lane*4;
    }
    STRATA_AMPERE_HD static constexpr int raw_nibble(uint32_t word,int half,int i) noexcept {
        return int((word>>(i*8+half*4))&15u);
    }
    STRATA_AMPERE_HD static constexpr int signed_code(uint32_t word,int half,int i) noexcept {
        return raw_nibble(word,half,i)-8;
    }
};
// Q4_1 preserves its independent affine minimum alongside scale.
// 16 B scales + 16 B minima + 128 B nibble-paired lane words.
struct Q41Tile8:Block32Tile8Base<20> {
    STRATA_AMPERE_HD static constexpr int min_offset(int s,int row) noexcept {
        return s*subblock_bytes+16+2*row;
    }
    STRATA_AMPERE_HD static constexpr int word_offset(int s,int lane) noexcept {
        return s*subblock_bytes+32+lane*4;
    }
};
// Packed immediate values derive from the common SSOT, not a second LUT.
struct Iq4NlCodebook {
    static constexpr int8_t values[16]={STRATA_IQ4NL_CODEBOOK_VALUES};
    static constexpr int value(int q) noexcept {return values[q];}
    static constexpr uint32_t packed_word(int group) noexcept {
        uint32_t w=0;
        for(int i=0;i<4;++i)w|=uint32_t(uint8_t(values[group*4+i]))<<(8*i);
        return w;
    }
};
inline constexpr uint32_t kIq4NlPackedW0=Iq4NlCodebook::packed_word(0),
    kIq4NlPackedW1=Iq4NlCodebook::packed_word(1),kIq4NlPackedW2=Iq4NlCodebook::packed_word(2),
    kIq4NlPackedW3=Iq4NlCodebook::packed_word(3);
struct Iq4NlSelectors {
    STRATA_AMPERE_HD static constexpr uint32_t low(uint32_t q) noexcept {return q&0x77777777u;}
    STRATA_AMPERE_HD static constexpr uint32_t high(uint32_t q) noexcept {
        return 0x32103210u|((q&0x88888888u)>>1);
    }
};

static_assert(Q8Tile8::tile_bytes==2176 && raw_block_bytes(kGgmlQ8_0)*8==Q8Tile8::tile_bytes);
static_assert(Q4Tile8::tile_bytes==1152 && raw_block_bytes(kGgmlQ4_0)*8==Q4Tile8::tile_bytes);
static_assert(raw_block_bytes(kGgmlIq4Nl)*8==Q4Tile8::tile_bytes);
static_assert(Q41Tile8::tile_bytes==1280&&raw_block_bytes(kGgmlQ4_1)*8==Q41Tile8::tile_bytes);
#undef STRATA_AMPERE_HD
} // namespace strata::kfd::cuda_ffn
