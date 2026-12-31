#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Independent SM86 adaptations of activation-sharing / async staging ideas.
#include "cuda_ffn_sm86.hpp"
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
    return enabled && (gate==kGgmlQ6K || up==kGgmlQ6K) &&
           ffn_quant::format(gate).uses_fp16() && ffn_quant::format(up).uses_fp16() &&
           gate!=kGgmlQ8_0 && up!=kGgmlQ8_0;
}
// The same admission is used by dispatch, startup allocation and preflight.
// M=1 is the least capable row shape; if it fuses, all supported M fuse.
[[nodiscard]] constexpr bool ampere_needs_generic_gu(bool mixed_m1, int rows,
                                                       uint32_t gate, uint32_t up, bool q6_fuse=false) noexcept {
    if(ampere_fuse_q6_gu(q6_fuse,gate,up) || (gate==kGgmlQ8_0 && up==kGgmlQ8_0))return false;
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
// Local receipt belongs to an actual launch or a graph's capture recipe.
// Capture itself is never a successful execution. Merge only after the
// output DMA/fence completes. Counts are independent of row/condition counts.
struct AmpereExecutionReceipt {
    bool active{};
    uint64_t mixed_selected{},mixed_eligible{},cp_selected{},cp_eligible{},q6_selected{},q6_eligible{},row_selected{},row_eligible{},graph_selected{},graph_eligible{},tail_selected{},tail_eligible{};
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
    constexpr void add_if_complete(const AmpereExecutionReceipt& r,bool completed) noexcept {
        if(active && r.active && completed){mixed_selected+=r.mixed_selected;mixed_eligible+=r.mixed_eligible;
            cp_selected+=r.cp_selected;cp_eligible+=r.cp_eligible;
            q6_selected+=r.q6_selected;q6_eligible+=r.q6_eligible;
            row_selected+=r.row_selected;row_eligible+=r.row_eligible;
            graph_selected+=r.graph_selected;graph_eligible+=r.graph_eligible;
            tail_selected+=r.tail_selected;tail_eligible+=r.tail_eligible;}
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
// One physical Q8_0 block = 2-byte FP16 scale and 32 signed bytes.
// Eight output rows x eight K-subblocks, no padding or promoted weight.
// Per-subblock [16 B scales][128 B half16 lane words][128 B half16 lane words].
// Lane words pack two adjacent values at k4*2 and k4*2+8 in MMA B order.
struct Q8Tile8 {
    static constexpr int physical_bytes=34,subblock_bytes=8*physical_bytes,
        tile_bytes=8*subblock_bytes;
    static_assert(tile_bytes==2176 && tile_bytes%16==0);
    STRATA_AMPERE_HD static constexpr size_t raw_offset(int row,int nb,int kb,int s) noexcept {
        return (static_cast<size_t>(row)*nb*8+kb*8+s)*physical_bytes;
    }
    STRATA_AMPERE_HD static constexpr int scale_offset(int s,int row) noexcept {
        return s*subblock_bytes+2*row;
    }
    STRATA_AMPERE_HD static constexpr int word_offset(int s,int half,int lane) noexcept {
        return s*subblock_bytes+16+half*128+lane*4;
    }
    STRATA_AMPERE_HD static constexpr int code_index(int half,int k4,int i) noexcept {
        return half*16+k4*2+(i>=2?8:0)+(i&1);
    }
    STRATA_AMPERE_HD static constexpr bool finite_scale(uint16_t x) noexcept {
        return (x&0x7c00u)!=0x7c00u;
    }
};
static_assert(raw_block_bytes(kGgmlQ8_0)*8==Q8Tile8::tile_bytes);
#undef STRATA_AMPERE_HD
} // namespace strata::kfd::cuda_ffn
