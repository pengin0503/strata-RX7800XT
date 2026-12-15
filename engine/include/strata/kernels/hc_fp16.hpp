// An in-place, all-or-nothing format change for immutable BF16 HC matrices.
// No rounding is permitted, including at signed zero and the half-subnormal
// boundary. The default and unsupported-reader weight layout is still BF16.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

namespace strata::kernels::hc_fp16 {
constexpr bool representable(uint16_t bf) noexcept {
    const unsigned mag = bf & 0x7fffu;
    if (mag == 0) return true;
    const unsigned e = mag >> 7;
    if (e >= 110 && e <= 142) return true;
    if (e < 103 || e > 109) return false; // rejects nonfinite, too small, and too large
    return (mag & ((1u << (110 - e)) - 1u)) == 0;
}

constexpr uint16_t convert_exact(uint16_t bf) noexcept {
    // Only call after representable() passed for the entire matrix.
    const unsigned mag = bf & 0x7fffu, sign = bf & 0x8000u;
    if (mag == 0) return uint16_t(sign);
    const unsigned e = mag >> 7;
    if (e >= 113) return uint16_t(sign | ((mag - (112u << 7)) << 3));
    const unsigned mant = 128u + (mag & 127u);
    return uint16_t(sign | (e >= 110 ? mant << (e - 110u) : mant >> (110u - e)));
}

inline bool convert_matrix(void* bytes, size_t count) noexcept {
    if (!bytes || !count) return false;
    auto* p = static_cast<unsigned char*>(bytes);
    // Staging batches can include odd-byte tensors. Do not cast to a
    // uint16_t* or let a failed tail partially replace canonical bytes.
    for (size_t i = 0; i < count; ++i) {
        uint16_t b;
        std::memcpy(&b, p + 2*i, 2);
        if (!representable(b)) return false;
    }
    for (size_t i = 0; i < count; ++i) {
        uint16_t b;
        std::memcpy(&b, p + 2*i, 2);
        b = convert_exact(b);
        std::memcpy(p + 2*i, &b, 2);
    }
    return true;
}

constexpr bool matrix_name(std::string_view s) noexcept {
    if (s.size() < 6 || s.substr(0, 4) != "blk.") return false;
    s.remove_prefix(4);
    size_t k = 0;
    while (k < s.size() && s[k] >= '0' && s[k] <= '9') ++k;
    if (k == 0) return false;
    const auto suffix = s.substr(k);
    return suffix == ".hc_attn_up.weight" || suffix == ".hc_ffn_up.weight";
}
} // namespace strata::kernels::hc_fp16
