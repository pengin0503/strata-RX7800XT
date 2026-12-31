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
           ffn_quant::format(gate).uses_fp16() && ffn_quant::format(up).uses_fp16();
}
// The same admission is used by dispatch, startup allocation and preflight.
// M=1 is the least capable row shape; if it fuses, all supported M fuse.
[[nodiscard]] constexpr bool ampere_needs_generic_gu(bool mixed_m1, int rows,
                                                       uint32_t gate, uint32_t up, bool q6_fuse=false) noexcept {
    if(ampere_fuse_q6_gu(q6_fuse,gate,up))return false;
    const auto g = ffn_quant::format(gate), u = ffn_quant::format(up);
    return !((g.uses_i8() && u.uses_i8()) ||
             (g.family == ffn_quant::Family::q45 && u.family == ffn_quant::Family::q45 &&
              (rows > 1 || (gate == kGgmlQ4K && up == kGgmlQ4K) ||
               ampere_fuse_mixed_m1(mixed_m1,rows,gate,up))));
}
// Local receipt belongs to an actual launch or a graph's capture recipe.
// Capture itself is never a successful execution. Merge only after the
// output DMA/fence completes. Counts are independent of row/condition counts.
struct AmpereExecutionReceipt {
    bool active{};
    uint64_t mixed_selected{},mixed_eligible{},cp_selected{},cp_eligible{},q6_selected{},q6_eligible{};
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
    constexpr void add_if_complete(const AmpereExecutionReceipt& r,bool completed) noexcept {
        if(active && r.active && completed){mixed_selected+=r.mixed_selected;mixed_eligible+=r.mixed_eligible;
            cp_selected+=r.cp_selected;cp_eligible+=r.cp_eligible;
            q6_selected+=r.q6_selected;q6_eligible+=r.q6_eligible;}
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
#undef STRATA_AMPERE_HD
} // namespace strata::kfd::cuda_ffn
