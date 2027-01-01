#pragma once
// Physical GGUF wire geometry generated from terminal/tools/gguf_reader.py.
// This is independent of file-type labels, a model family, and any
// decoder/compute backend capability. Never use recognition as admission.
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace strata::quant {

struct GgufWireLayout {
    uint32_t id;
    const char* name;
    uint32_t elements;
    uint32_t bytes;
};

inline constexpr GgufWireLayout kGgufWireLayouts[] = {
// BEGIN GENERATED GGUF WIRE GEOMETRY
    {0, "F32", 1, 4},
    {1, "F16", 1, 2},
    {2, "Q4_0", 32, 18},
    {3, "Q4_1", 32, 20},
    {6, "Q5_0", 32, 22},
    {7, "Q5_1", 32, 24},
    {8, "Q8_0", 32, 34},
    {9, "Q8_1", 32, 36},
    {10, "Q2_K", 256, 84},
    {11, "Q3_K", 256, 110},
    {12, "Q4_K", 256, 144},
    {13, "Q5_K", 256, 176},
    {14, "Q6_K", 256, 210},
    {15, "Q8_K", 256, 292},
    {16, "IQ2_XXS", 256, 66},
    {17, "IQ2_XS", 256, 74},
    {18, "IQ3_XXS", 256, 98},
    {19, "IQ1_S", 256, 50},
    {20, "IQ4_NL", 32, 18},
    {21, "IQ3_S", 256, 110},
    {22, "IQ2_S", 256, 82},
    {23, "IQ4_XS", 256, 136},
    {24, "I8", 1, 1},
    {25, "I16", 1, 2},
    {26, "I32", 1, 4},
    {27, "I64", 1, 8},
    {28, "F64", 1, 8},
    {29, "IQ1_M", 256, 56},
    {30, "BF16", 1, 2},
    {34, "TQ1_0", 256, 54},
    {35, "TQ2_0", 256, 66},
    {39, "MXFP4", 32, 17},
    {40, "NVFP4", 64, 36},
    {41, "Q1_0", 128, 18},
    {42, "Q2_0", 64, 18},
    {43, "F8_E4M3", 1, 1},
    {143, "PTQ1_0", 128, 28},
    {144, "TQ2_T", 128, 34},
    {145, "TQK6", 128, 26},
    {146, "TQK7", 128, 30},
    {147, "TQP5", 128, 42},
    {148, "TQP6", 128, 50},
    {149, "TQP7", 128, 58},
// END GENERATED GGUF WIRE GEOMETRY
};

inline constexpr size_t kGgufWireLayoutCount = sizeof(kGgufWireLayouts) / sizeof(kGgufWireLayouts[0]);
inline constexpr bool gguf_wire_table_valid() noexcept {
    for (size_t i = 0; i < kGgufWireLayoutCount; ++i) {
        const auto& r = kGgufWireLayouts[i];
        if (!r.name || !r.name[0] || !r.elements || !r.bytes) return false;
        if (i && kGgufWireLayouts[i-1].id >= r.id) return false;
        for (size_t j = 0; j < i; ++j)
            if (std::string_view(kGgufWireLayouts[j].name) == r.name) return false;
    }
    return true;
}
static_assert(gguf_wire_table_valid(), "Invalid or duplicate generated GGUF wire descriptor");
static_assert(kGgufWireLayoutCount < 255, "one-byte layout index overflow");

inline constexpr auto kGgufWireById = [] {
    std::array<uint8_t,256> index{};
    for (auto& v : index) v = 255;
    for (size_t i = 0; i < kGgufWireLayoutCount; ++i)
        if (kGgufWireLayouts[i].id < index.size())
            index[kGgufWireLayouts[i].id] = static_cast<uint8_t>(i);
    return index;
}();

// Index queries also serve constexpr consumers that need coordinates
// without forming/comparing instrumented global pointers (GCC ASan).
inline constexpr size_t gguf_wire_index(uint32_t id) noexcept {
    if (id < kGgufWireById.size()) {
        const auto i = kGgufWireById[id];
        return i == 255 ? kGgufWireLayoutCount : static_cast<size_t>(i);
    }
    // The compact common-ID lookup does not limit future high IDs.
    for (size_t i=0;i<kGgufWireLayoutCount;++i)
        if(kGgufWireLayouts[i].id==id)return i;
    return kGgufWireLayoutCount;
}
inline constexpr const GgufWireLayout* gguf_wire_layout(uint32_t id) noexcept {
    const auto i=gguf_wire_index(id);
    return i==kGgufWireLayoutCount?nullptr:&kGgufWireLayouts[i];
}
inline constexpr const GgufWireLayout* gguf_wire_layout(std::string_view name) noexcept {
    for (const auto& r : kGgufWireLayouts) if (r.name == name) return &r;
    return nullptr;
}

// Flat packed blocks may have a tail block. A GGUF row instead requires
// every row to consist of whole blocks, even if the total element count
// is divisible by the block size. An overflow or malformed shape is not 0.
inline constexpr std::optional<uint64_t> fixed_block_wire_bytes(
    uint32_t block_elements, uint32_t block_bytes, uint64_t elements,
    uint64_t row_width = 0) noexcept {
    if (!block_elements || !block_bytes) return std::nullopt;
    if (row_width && (!elements || elements % row_width || row_width % block_elements)) return std::nullopt;
    const uint64_t blocks = elements / block_elements + (elements % block_elements != 0);
    if (blocks > (std::numeric_limits<uint64_t>::max)() / block_bytes) return std::nullopt;
    return blocks * block_bytes;
}

} // namespace strata::quant
