#pragma once
#include "strata/artifact/gguf_block_geometry.hpp"
#include "strata/kernels/iq_format_list.hpp"
#include <cstddef>
#include <limits>
#include <climits>

namespace strata::kernels::iq_contract {
struct Roles { bool embed, dequant, gu, down, mmvq; };
constexpr Roles roles(int t) noexcept {
    switch (t) {
#define STRATA_IQ_BOOL_0 false
#define STRATA_IQ_BOOL_1 true
#define STRATA_IQ_BOOL_Q6 STRATA_IQ_Q6_FLAG
#define ROW(X,T,B,F,G,D,V,Q) case T: return {true, STRATA_IQ_BOOL_##Q, STRATA_IQ_BOOL_##G, STRATA_IQ_BOOL_##D, STRATA_IQ_BOOL_##V};
        STRATA_IQ_FORMATS(ROW, unused)
#undef ROW
#undef STRATA_IQ_BOOL_0
#undef STRATA_IQ_BOOL_1
#undef STRATA_IQ_BOOL_Q6
    default: return {};
    }
}
constexpr std::size_t row_bytes(int t, int64_t n) noexcept {
    int elems=0, bytes=0;
    if (!roles(t).embed || !block_geometry(t,elems,bytes) || n<=0 || n%elems) return 0;
    const auto blocks = uint64_t(n/elems);
    return blocks > (std::numeric_limits<std::size_t>::max)()/bytes ? 0 : std::size_t(blocks)*bytes;
}
constexpr int wire_block_bytes(int t) noexcept {
    int elems=0, bytes=0; return block_geometry(t,elems,bytes) ? bytes : 0;
}
constexpr int wire_block_values(int t) noexcept {
    int elems=0, bytes=0; return block_geometry(t,elems,bytes) ? elems : 0;
}
struct Blob { std::size_t gu_row=0, d_row=0, up_off=0, down_off=0, bytes=0, tail_off=0; };
// One checked computation for loader admission and actual uploaded blob layout.
constexpr Blob blob(int gu, int dn, int64_t hidden, int64_t ff) noexcept {
    if (!roles(gu).gu || !roles(dn).down || hidden <= 0 || hidden > INT_MAX || ff <= 0 || ff > INT_MAX ||
        hidden % 256 || hidden > INT64_MAX / ff) return {};
    auto g=row_bytes(gu,hidden), d=row_bytes(dn,ff);
    constexpr auto max=(std::numeric_limits<std::size_t>::max)();
    // Prompt dequant grid is hidden/256*FF in x. Native expert uses flattened int64 extents.
    if (!g || !d || hidden/256 > INT_MAX/ff || uint64_t(ff)>max/g/2 || uint64_t(hidden)>max/d) return {};
    const std::size_t up=std::size_t(ff)*g, down=2*up, dbytes=std::size_t(hidden)*d;
    const std::size_t tail=(gu==40 || dn==40)?16:0;
    if (dbytes>max-down || tail>max-down-dbytes) return {};
    const std::size_t raw=down+dbytes;
    return {g,d,up,down,raw+tail,tail?raw:0};
}
constexpr bool flat_grid(int64_t n, int out_bytes) noexcept {
    return n>0 && n%256==0 && n/256<=INT_MAX && uint64_t(n)<=(std::numeric_limits<std::size_t>::max)()/out_bytes;
}
} // namespace strata::kernels::iq_contract
