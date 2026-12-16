// Startup admission for a decode-only Q8_0 HC image. The canonical BF16
// matrix remains valid for every reader; a compressed image is an optimization,
// never permission to accept a different set of model weights.
#pragma once
#include "strata/kernels/f16_bits.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace strata::kernels::hc_exact_q8 {
inline constexpr size_t kInput = 256, kOutput = 8192, kLayers = 40;
inline constexpr size_t kMatrices = kLayers * 2, kElements = kInput * kOutput;
inline constexpr size_t kBlockCodes = 32, kSourceBlock = 34;
inline constexpr size_t kMatrixBytes = kElements / kBlockCodes * kSourceBlock;
inline constexpr size_t kSlabBytes = kMatrixBytes * kMatrices;
static_assert(kMatrixBytes % 16 == 0);

constexpr size_t slot(std::string_view name, bool down = false) noexcept {
    if (name.substr(0, 4) != "blk.") return kMatrices;
    name.remove_prefix(4);
    size_t layer = 0, digits = 0;
    while (digits < name.size() && name[digits] >= '0' && name[digits] <= '9') {
        layer = layer * 10 + (name[digits] - '0');
        if (++digits > 2 || layer >= kLayers) return kMatrices;
    }
    if (digits == 0 || (digits > 1 && name[0] == '0')) return kMatrices;
    const auto tail = name.substr(digits);
    return tail == (down ? ".hc_attn_down.weight" : ".hc_attn_up.weight") ? 2 * layer :
           tail == (down ? ".hc_ffn_down.weight" : ".hc_ffn_up.weight") ? 2 * layer + 1 : kMatrices;
}

// Row-major [down-output][HC*embedding], with eight disjoint
// channel/half slices. Four adjacent lanes share one FP16 scale.
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr size_t down_offset(unsigned row, unsigned slice, unsigned pass, unsigned lane) noexcept {
    return size_t(row) * kOutput + size_t(slice) * 1024 + (pass * 32 + lane) * 8;
}

constexpr bool finite_scale(uint16_t bits) noexcept { return (bits & 0x7c00u) != 0x7c00u; }

inline uint16_t canonical_bf16(float s, uint8_t byte) noexcept {
    const int code = byte < 128 ? byte : int(byte) - 256;
    // Half × int8 has at most 18 significant binary bits. The product is
    // exact in float, is never an FP32 subnormal and includes signed zero.
    const float v = s * float(code);
    uint32_t bits;
    std::memcpy(&bits, &v, sizeof bits);
    return uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// Nonoverlapping caller-owned buffers. By default a rejected tensor leaves
// planar untouched. A private, discardable upload slot can instead snapshot
// and verify one mapped block at a time. Only true allows publication.
template<bool PrivateScratch = false>
inline bool encode_matching(const uint8_t* raw, size_t raw_bytes, const uint16_t* canonical,
                            size_t elements, uint8_t* planar, size_t planar_bytes) noexcept {
    if (!raw || !canonical || !planar || !elements || elements % kBlockCodes) return false;
    const size_t blocks = elements / kBlockCodes;
    if (blocks > SIZE_MAX / kSourceBlock || raw_bytes != blocks * kSourceBlock ||
        planar_bytes != raw_bytes) return false;
    const auto stage = [&](size_t b) {
        const uint8_t* src = raw + b * kSourceBlock;
        std::memcpy(planar + b * kBlockCodes, src + 2, kBlockCodes);
        std::memcpy(planar + elements + 2 * b, src, 2);
    };
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t* scale = raw + b * kSourceBlock;
        const uint8_t* codes = scale + 2;
        if constexpr (PrivateScratch) {
            // Verify the actual upload bytes, never re-read the mapping
            // after the check (e.g. if the source was modified in place).
            stage(b);
            scale = planar + elements + 2 * b;
            codes = planar + b * kBlockCodes;
        }
        const uint16_t h = uint16_t(unsigned(scale[0]) | (unsigned(scale[1]) << 8));
        if (!finite_scale(h)) return false;
        const float s = strata::kernels::f32_from_f16(h);
        for (size_t j = 0; j < kBlockCodes; ++j)
            if (canonical[b * kBlockCodes + j] != canonical_bf16(s, codes[j])) return false;
    }
    if constexpr (!PrivateScratch)
        for (size_t b = 0; b < blocks; ++b) stage(b);
    return true;
}
} // namespace strata::kernels::hc_exact_q8
