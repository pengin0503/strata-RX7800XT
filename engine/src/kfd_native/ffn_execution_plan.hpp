#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// Shared FFN physical execution contract. A semantic FFN is two projections,
// SiLU*up, and one down projection. A split partitions the intermediate axis;
// down is a column slice, never a contiguous vocabulary-style row slice.
// This header prices and binds bytes, not kernel availability or model names.
#include "ffn_quant_contract.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace strata::kfd::ffn_plan {
enum class Role : uint8_t { Gate, Up, Down };
enum class Owner : uint8_t { None, Amd, Cuda };
enum class Layout : uint8_t { Tile16, Tile8 };

struct ActivationDemand {
    bool f16{}, packed{};
};
struct Projection {
    Role role{};
    Owner owner{};
    Layout layout{};
    uint32_t wire{};
    uint64_t n{}, k{}, row_bytes{}, bytes{};
};
struct LocalFfn {
    Projection gate{},up{},down{};
    ActivationDemand gu{},down_input{};
    uint64_t bytes{};
};

[[nodiscard]] constexpr std::optional<Projection> projection(
    Role role,Owner owner,uint32_t wire,int32_t n,int32_t k) noexcept {
    if(owner!=Owner::Amd&&owner!=Owner::Cuda)return {};
    if(n<=0||k<=0)return {};
    const auto bytes=ffn_quant::matrix_bytes(wire,uint64_t(n),uint64_t(k));
    if(!bytes)return {};
    return Projection{role,owner,owner==Owner::Amd?Layout::Tile16:Layout::Tile8,
        wire,uint64_t(n),uint64_t(k),bytes/uint64_t(n),bytes};
}
[[nodiscard]] constexpr std::optional<LocalFfn> local_ffn(
    uint32_t gate,uint32_t up,uint32_t down,int32_t h,int32_t i,Owner owner) noexcept {
    const auto g=projection(Role::Gate,owner,gate,i,h);
    const auto u=projection(Role::Up,owner,up,i,h);
    const auto d=projection(Role::Down,owner,down,h,i);
    if(!g||!u||!d||u->bytes>UINT64_MAX-g->bytes||d->bytes>UINT64_MAX-g->bytes-u->bytes)return {};
    const auto gf=ffn_quant::format(gate),uf=ffn_quant::format(up),df=ffn_quant::format(down);
    return LocalFfn{*g,*u,*d,{gf.uses_fp16()||uf.uses_fp16(),gf.uses_i8()||uf.uses_i8()},
        {df.uses_fp16(),df.uses_i8()},g->bytes+u->bytes+d->bytes};
}

// All offsets are relative to the actual original GGUF tensor. Bytes is
// resident packed payload; span includes holes in the *source* down matrix.
// Keeping these separate prevents accounting or reading a whole-row gap.
struct MatrixSlice {
    Projection projection{};
    uint64_t source_offset{}, source_stride{}, source_span{};
};
[[nodiscard]] constexpr std::optional<MatrixSlice> source_slice(
    Projection p,uint64_t offset,uint64_t stride,uint64_t full_bytes) noexcept {
    constexpr uint64_t lim=uint64_t(std::numeric_limits<ptrdiff_t>::max());
    if(!p.n||!p.k||!p.row_bytes||!p.bytes||p.n>UINT64_MAX/p.row_bytes||
       p.bytes!=p.n*p.row_bytes||offset>lim||offset>full_bytes||stride<p.row_bytes||
       p.row_bytes>lim-offset||p.n-1>(lim-offset-p.row_bytes)/stride)return {};
    const uint64_t span=(p.n-1)*stride+p.row_bytes;
    if(span>full_bytes-offset)return {};
    return MatrixSlice{p,offset,stride,span};
}
struct DeviceSlice {
    MatrixSlice gate{},up{},down{};
    ActivationDemand gu{},down_input{};
    uint64_t bytes{};
    [[nodiscard]] constexpr LocalFfn local() const noexcept {
        return {gate.projection,up.projection,down.projection,gu,down_input,bytes};
    }
};
struct SplitFfn {
    DeviceSlice amd{},cuda{};
};
[[nodiscard]] constexpr std::optional<SplitFfn> split_ffn(
    uint32_t gate,uint32_t up,uint32_t down,int32_t h,int32_t total,int32_t amd) noexcept {
    if(amd<=0||amd>total)return {};
    const auto full=local_ffn(gate,up,down,h,total,Owner::Amd);
    const auto ap=local_ffn(gate,up,down,h,amd,Owner::Amd);
    if(!full||!ap)return {};
    const auto make=[&](const LocalFfn& local,uint64_t go,uint64_t uo,uint64_t d_o)
        constexpr ->std::optional<DeviceSlice> {
        auto g=source_slice(local.gate,go,full->gate.row_bytes,full->gate.bytes);
        auto u=source_slice(local.up,uo,full->up.row_bytes,full->up.bytes);
        auto d=source_slice(local.down,d_o,full->down.row_bytes,full->down.bytes);
        if(!g||!u||!d)return {};
        return DeviceSlice{*g,*u,*d,local.gu,local.down_input,local.bytes};
    };
    auto a=make(*ap,0,0,0);
    if(!a)return {};
    if(amd==total)return SplitFfn{*a,{}};
    const auto np=local_ffn(gate,up,down,h,total-amd,Owner::Cuda);
    if(!np||np->bytes!=full->bytes-ap->bytes)return {};
    const auto n=make(*np,ap->gate.bytes,ap->up.bytes,ap->down.row_bytes);
    if(!n)return {};
    return SplitFfn{*a,*n};
}
} // namespace strata::kfd::ffn_plan
