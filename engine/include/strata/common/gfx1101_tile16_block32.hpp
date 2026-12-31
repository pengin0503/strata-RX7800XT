#pragma once
// Exact native Tile16 layout for 32-element GGUF blocks with a F16 scale.
// Distinct wire codecs share geometry only, never reinterpret each other.
#include "strata/artifact/gguf_block_geometry.hpp"
#include <cstdint>

namespace strata::gfx1101 {
template<quant::Type Wire> struct Tile16Block32 {
    static_assert(Wire==quant::Type::Q8_0||Wire==quant::Type::Q4_0||
                  Wire==quant::Type::IQ4_NL||Wire==quant::Type::Q4_1);
    static constexpr uint32_t raw_block_bytes=[]{
        int elems=0,bytes=0;
        return strata::block_geometry(static_cast<uint32_t>(Wire),elems,bytes)&&elems==32&&bytes>2?
            static_cast<uint32_t>(bytes):0u;
    }();
    static_assert(raw_block_bytes!=0);
    static constexpr uint32_t rows=16,subblocks=8;
    static constexpr bool affine=Wire==quant::Type::Q4_1;
    static constexpr uint32_t raw_params_bytes=affine?4u:2u;
    static constexpr uint32_t min_plane_offset=rows*2;
    static constexpr uint32_t scale_plane_bytes=rows*raw_params_bytes;
    static constexpr uint32_t codes_per_row_bytes=raw_block_bytes-raw_params_bytes;
    static constexpr uint32_t subtile_bytes=rows*raw_block_bytes;
    static constexpr uint32_t supertile_bytes=subblocks*subtile_bytes;
    static constexpr uint32_t raw_superblock_bytes=subblocks*raw_block_bytes;
    static_assert(subtile_bytes%16==0&&supertile_bytes%16==0);
};
using Tile16Q8=Tile16Block32<quant::Type::Q8_0>;
using Tile16Q4_0=Tile16Block32<quant::Type::Q4_0>;
using Tile16IQ4NL=Tile16Block32<quant::Type::IQ4_NL>;
using Tile16Q4_1=Tile16Block32<quant::Type::Q4_1>;
static_assert(Tile16Q8::subtile_bytes==544&&Tile16Q8::supertile_bytes==4352);
static_assert(Tile16Q4_0::subtile_bytes==288&&Tile16Q4_0::supertile_bytes==2304);
static_assert(Tile16IQ4NL::subtile_bytes==288&&Tile16IQ4NL::supertile_bytes==2304);
static_assert(Tile16Q4_1::subtile_bytes==320&&Tile16Q4_1::supertile_bytes==2560);
} // namespace strata::gfx1101
