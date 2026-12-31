// SPDX-License-Identifier: LGPL-3.0-or-later
// Adapted from Strata #12272. A bounded host stripe is reused for single-GPU,
// split-GPU and mapped-host uploads. No full-size quantized shadow head.
#pragma once
#include "strata/kernels/f16_bits.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
namespace strata::core::bf16_head {
inline constexpr size_t stripe_blocks = 8192;
template<class Sink>
bool encode(const void* src, size_t blocks, uint8_t* scratch, size_t scratch_bytes, Sink sink) {
    if (!src || !scratch || !blocks || scratch_bytes < 34 || blocks > SIZE_MAX / 64) return false;
    const auto* raw = static_cast<const uint8_t*>(src);
    for (size_t base = 0; base < blocks;) {
        const size_t count = std::min(blocks-base, scratch_bytes / 34);
        for (size_t b = 0; b < count; ++b) {
            float v[32], amax = 0;
            for (size_t j = 0; j < 32; ++j) {
                uint16_t h; std::memcpy(&h, raw + (base+b)*64 + j*2, 2);
                uint32_t u = uint32_t(h) << 16; std::memcpy(&v[j], &u, 4);
                if (!std::isfinite(v[j])) return false;
                amax = std::max(amax, std::fabs(v[j]));
            }
            const float d = amax / 127.f;
            const uint16_t h = kernels::f16_from_f32(d);
            // Invalid scales must never enter the native head or the draft sampler.
            if ((h & 0x7c00u) == 0x7c00u || (amax != 0.f && !h)) return false;
            auto* out = scratch + b*34; std::memcpy(out, &h, 2);
            const float inv = d ? 1.f/d : 0.f;
            for (size_t j = 0; j < 32; ++j) out[2+j] = uint8_t(int8_t(std::lround(v[j]*inv)));
        }
        if (!sink(base*34, scratch, count*34)) return false;
        base += count;
    }
    return true;
}
}
