#pragma once
// Wire IDs identify the packed format, NOT the model or its file-level LF type.
// A registration is operation-specific: a layout converter need not have a dot kernel.
// Tile16 means the actual repacked kernel layout; raw GGUF bytes are not interchangeable.
#include "strata/quant/types.hpp"
#include <cstdint>
#include <limits>
#include <optional>
#include <span>

namespace strata::gfx1101 {
enum class WeightLayout { RawGguf, Tile16 };
enum class RowFamily { None, KQuantF16, IQ3I8, Q6Wmma };
enum class KernelSlot { Missing, Q4K, Q5K, Q6K, IQ3XXS, IQ3S, Q8 };
struct QuantOp { KernelSlot slot; RowFamily row; bool repack; };
[[nodiscard]] constexpr QuantOp quant_op(uint32_t wire) noexcept {
    if (wire > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) return {};
    using strata::quant::Type;
    switch(static_cast<Type>(wire)) {
    case Type::Q4_K: return {KernelSlot::Q4K, RowFamily::KQuantF16, true};
    case Type::Q5_K: return {KernelSlot::Q5K, RowFamily::KQuantF16, true};
    case Type::Q6_K: return {KernelSlot::Q6K, RowFamily::Q6Wmma, true};
    case Type::IQ3_XXS: return {KernelSlot::IQ3XXS, RowFamily::IQ3I8, true};
    case Type::IQ3_S: return {KernelSlot::IQ3S, RowFamily::IQ3I8, true};
    case Type::Q8_0:  return {KernelSlot::Q8, RowFamily::None, true};
    default: return {KernelSlot::Missing, RowFamily::None, false};
    }
}
// The driver supplies resolved handles. An absent symbol never falls back to another codec.
template<class T> struct KernelBank {
    T q4k{}, q5k{}, q6k{}, iq3xxs{}, iq3s{}, q8{};
    [[nodiscard]] constexpr T get(KernelSlot slot) const noexcept {
        switch(slot) {
        case KernelSlot::Q4K: return q4k;
        case KernelSlot::Q5K: return q5k;
        case KernelSlot::Q6K: return q6k;
        case KernelSlot::IQ3XXS: return iq3xxs;
        case KernelSlot::IQ3S: return iq3s;
        case KernelSlot::Q8: return q8;
        default: return T{};
        }
    }
};
struct RowProjection { KernelSlot slot; RowFamily family; uint32_t gx, gy, threads; };
[[nodiscard]] constexpr std::optional<RowProjection> row_projection(
        uint32_t wire, WeightLayout layout, int32_t n, int32_t k, uint32_t m) noexcept {
    const auto op=quant_op(wire);
    if (layout!=WeightLayout::Tile16 || op.row==RowFamily::None || n<=0 || k<=0 ||
        n%16 || k%256 || (m!=1 && m!=8 && m!=16 && m!=32 && m!=64)) return {};
    // Row-specialized GPU code uses signed 32-bit element indexes for X/Y.
    if (static_cast<uint64_t>(n)*m>std::numeric_limits<int32_t>::max() ||
        static_cast<uint64_t>(k)*m>std::numeric_limits<int32_t>::max()) return {};
    const auto N=static_cast<uint32_t>(n);
    if (op.row==RowFamily::Q6Wmma) return RowProjection{op.slot,op.row,(N+63u)/64u,(m+15u)/16u,128};
    const auto groups=(op.row==RowFamily::IQ3I8)?(m+7u)/8u:m;
    return RowProjection{op.slot,op.row,((N+31u)/32u)*groups,1,64};
}
// GGUF stores the contracting dimension first; transposed tensors with the
// same element count are not compatible. Repack input is not yet Tile16.
[[nodiscard]] constexpr bool repack_for_row(uint32_t wire, std::span<const uint64_t> dims,
        int32_t n, int32_t k) noexcept {
    return dims.size()==2 && n>0 && k>0 && dims[0]==static_cast<uint64_t>(k) &&
           dims[1]==static_cast<uint64_t>(n) && quant_op(wire).repack &&
           row_projection(wire,WeightLayout::Tile16,n,k,1).has_value();
}
} // namespace strata::gfx1101
