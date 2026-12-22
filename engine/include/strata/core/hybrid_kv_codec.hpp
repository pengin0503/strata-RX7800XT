#pragma once

#include <cstdlib>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

// Mirror kv_q4.cu and qsa_decode_attn.cu exactly: only the literal "1" opts in.
inline bool hybrid_v_tq4_enabled() {
    const char* v = std::getenv("STRATA_KV_V_TQ4");
    return v && v[0] == '1' && v[1] == '\0';
}

// Only for persisted snapshots, not for the device block movers. Keep low
// nibble 3 (K8V4) and the rotation bit. Old 3/19 images stored either codec
// without saying which, so neither is safe to reinterpret across restarts.
inline constexpr int kHybridFormatBase = 3;
inline constexpr int kHybridFormatRotBit = 16;
inline constexpr int kHybridFormatQ4Bit = 32;
inline constexpr int kHybridFormatTq4Bit = 64;
static_assert((kHybridFormatBase & (kHybridFormatRotBit | kHybridFormatQ4Bit | kHybridFormatTq4Bit)) == 0,
              "hybrid snapshot format bits must be disjoint");

constexpr int hybrid_snapshot_format(bool rotated, bool tq4) {
    return kHybridFormatBase | (rotated ? kHybridFormatRotBit : 0) | (tq4 ? kHybridFormatTq4Bit : kHybridFormatQ4Bit);
}


// Wave s11p76: Hybrid K8V4 / V-TQ4 midpoint & 4-bit LMQ cubic companding helpers.
inline constexpr float kHybridKvInvSqrt32 = ::strata::gfx1101::ext_wave5::kInvSqrt32;
inline constexpr float kHybridKvLmqDefaultA = ::strata::gfx1101::ext_wave5::kLmqDefaultA;

[[nodiscard]] constexpr int hybrid_kv_midpoint_quant_w5(float x_norm, int bits) noexcept {
    return ::strata::gfx1101::ext_wave5::kv_midpoint_quant(x_norm, bits);
}

[[nodiscard]] inline int hybrid_v_tq4_lmq_encode_w5(
    float x_norm,
    float a = kHybridKvLmqDefaultA) noexcept {
    const ::strata::gfx1101::ext_wave5::LmqCubic<4> codec(a);
    return codec.encode(x_norm);
}

[[nodiscard]] constexpr float hybrid_v_tq4_lmq_decode_w5(
    int q,
    float a = kHybridKvLmqDefaultA) noexcept {
    const ::strata::gfx1101::ext_wave5::LmqCubic<4> codec(a);
    return codec.decode(q);
}

} // namespace strata::core
