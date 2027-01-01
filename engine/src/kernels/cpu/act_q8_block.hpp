#pragma once
#include "strata/kernels/cpu/expert.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::kernels::cpu::act_q8_block {
// For IEEE float, ordered unsigned magnitudes put *all* NaNs and infinities
// after finite inputs. Unlike maxps the result cannot discard a NaN by lane order.
inline bool scale(uint32_t max_bits, ActQ& a, int k, float& d, float& inv) noexcept {
    if (max_bits != 0 && max_bits < 0x7f800000u) {
        float max_abs; std::memcpy(&max_abs, &max_bits, sizeof(max_abs));
        d = max_abs / 127.0f;
        if (d > 0.f) {
            inv = 1.0f / d;
            uint32_t bits; std::memcpy(&bits, &inv, sizeof(bits));
            if (bits != 0 && bits < 0x7f800000u) return true;
        }
    }
    std::memset(a.q + k * QKA, 0, QKA);
    a.scale[k] = 0.f; a.sum[k] = 0; a.hx[k] = 0.f;
    return false;
}
} // namespace strata::kernels::cpu::act_q8_block
