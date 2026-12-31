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
