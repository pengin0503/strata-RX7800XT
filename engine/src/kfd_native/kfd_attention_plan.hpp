#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include "ffn_quant_contract.hpp"
#include <optional>
#include <algorithm>
#include <cstddef>

namespace strata::kfd::attention_plan {
// Post-admission bindings: native row and WMMA kernels read Tile16 weights.
// No pointer/extent from a state dictionary is inferred from its name.
struct Matrix {
    uint64_t va{},bytes{};
    uint32_t wire{};
    int32_t n{},k{};
};
struct Layer { Matrix q,k,v,gate,o; };
[[nodiscard]] constexpr std::optional<Matrix> matrix(uint32_t wire,int32_t n,int32_t k,
        uint64_t bytes,uint64_t va) noexcept {
    if(!va||!bytes||n<=0||n%16||k<=0||bytes>UINT64_MAX-va||
       ffn_quant::matrix_bytes(wire,uint64_t(n),uint64_t(k))!=bytes)return {};
    return Matrix{va,bytes,wire,n,k};
}
[[nodiscard]] constexpr bool can_pair(const Matrix& a,const Matrix& b,uint32_t wire,
                                       bool kernel) noexcept {
    return kernel&&a.va&&b.va&&a.wire==wire&&b.wire==wire&&a.n==b.n&&a.k==b.k;
}
// Reserve bytes in the order consumed by the native slab. On failure the
// caller cannot accidentally allocate a wrapped size.
[[nodiscard]] constexpr std::optional<uint64_t> reserve_aligned(uint64_t& cursor,uint64_t bytes) noexcept {
    if(!bytes||cursor>UINT64_MAX-255)return {};
    const auto off=(cursor+255)&~uint64_t(255);
    if(bytes>UINT64_MAX-off)return {};
    cursor=off+bytes;return off;
}
[[nodiscard]] constexpr bool drop_entry_plane(bool opt_in,bool consumers_bound,bool needed) noexcept {
    return opt_in&&consumers_bound&&!needed;
}
struct LmSlice {
    int32_t amd_rows,cuda_rows;
    uint64_t row_bytes,amd_bytes,cuda_offset;
    [[nodiscard]] constexpr int32_t amd_tiles(int32_t width) const noexcept {
        if(width<=0)return 0;
        return amd_rows/width+(amd_rows%width!=0);
    }
    // Each FP32 value or int32 ID plane is shared, not simultaneously live:
    // short row LM: 32 vocab rows/tile; verify: 64. The 128-row screen-refine
    // has <=ceil(V/128) partials and is only active with an unsplit head.
    [[nodiscard]] constexpr uint64_t partial_plane_bytes(bool row_prefill,bool compact_short,
                                                          uint32_t verify_rows) const noexcept {
        const uint64_t short_rows=row_prefill&&!compact_short?16u:1u;
        return std::max(short_rows*uint64_t(amd_tiles(32)),uint64_t(verify_rows)*amd_tiles(64))*4u;
    }
};
// Only the existing exact Q6_K head has this ABI. The CUDA suffix is raw
// row-major GGUF, not an offset into the repacked AMD Tile16 device slab.
[[nodiscard]] constexpr std::optional<LmSlice> lm_slice(uint32_t wire,int32_t h,int32_t v,
        int32_t amd,uint64_t source_bytes) noexcept {
    if(wire!=ffn_quant::kGgmlQ6K||h<=0||v<=0||v%16||amd<=0||amd>v||amd%16)return {};
    const auto row=ffn_quant::matrix_bytes(wire,1,uint64_t(h));
    const auto full=ffn_quant::matrix_bytes(wire,uint64_t(v),uint64_t(h));
    if(!row||!full||full!=source_bytes||full>PTRDIFF_MAX)return {};
    const uint64_t prefix=uint64_t(amd)*row;
    return LmSlice{amd,v-amd,row,prefix,prefix};
}
} // namespace strata::kfd::attention_plan
