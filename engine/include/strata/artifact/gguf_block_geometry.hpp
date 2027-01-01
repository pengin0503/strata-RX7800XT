#pragma once
#include <cstdint>
#include "strata/quant/types.hpp"  // preserve existing named wire-ID API
#include "strata/quant/gguf_wire_layout.hpp"

namespace strata {

// Historical artifact reader support. Keep byte sizing and display roles
// separate from the physical registry: a newly recognized format does
// not leak into legacy native weight admission.
inline constexpr bool artifact_gguf_geometry_admitted(uint32_t id) noexcept {
    return (id <= 24 && id != 4 && id != 5 && id != 15) ||
           id == 29 || id == 30 || id == 39 || id == 40 || id == 42 ||
           (id >= 143 && id <= 149);
}

inline constexpr const char* ggml_type_name(uint32_t id) {
    const bool visible = artifact_gguf_geometry_admitted(id) ||
        id == 15 || id == 34 || id == 35 || id == 41;
    const auto* r = visible ? quant::gguf_wire_layout(id) : nullptr;
    return r ? r->name : "?";
}

// Existing geometry/legacy admission wrapper: exactly the previous set of
// supported IDs. Raw inspection of other physical formats uses the explicit
// quant::gguf_wire_layout query instead of changing this contract.
inline constexpr bool block_geometry(uint32_t id, int& elems, int& bytes) {
    if(!artifact_gguf_geometry_admitted(id))return false;
    const auto i=quant::gguf_wire_index(id);
    if(i==quant::kGgufWireLayoutCount)return false;
    const auto& r=quant::kGgufWireLayouts[i];
    elems=static_cast<int>(r.elements);
    bytes=static_cast<int>(r.bytes);
    return true;
}

} // namespace strata
