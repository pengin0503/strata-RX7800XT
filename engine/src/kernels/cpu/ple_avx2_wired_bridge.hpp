#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
//
// Track 6 — CPU PLE AVX2 Prefetch Gather Wired Bridge
//
// Safely wires `engine/src/kernels/cpu/ple_avx2_prefetch_gather.hpp` into a
// clean dispatch interface under `strata::kernels::cpu::ple_bridge`:
//   - Uses AVX2+FMA software-prefetched kernels when compiled with
//     `__x86_64__ && __AVX2__ && __FMA__` (STRATA_T9_HAVE_AVX2_FMA == 1).
//   - Automatically falls back to bit-exact scalar implementations when
//     `__AVX2__` / `__FMA__` is not defined (or when STRATA_PLE_AVX2_GATHER=0).
//   - Zero global mutable scratch pointers; fully re-entrant / thread-safe.

#include "ple_avx2_prefetch_gather.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels::cpu::ple_bridge {

namespace t9 = strata::kernels::cpu::track9;

inline constexpr bool kHaveAvx2Fma = (STRATA_T9_HAVE_AVX2_FMA != 0);
inline constexpr const char* kActiveBackendName =
    kHaveAvx2Fma ? "avx2+fma+prefetch" : "scalar-fallback";

// Default-ON kill-switch: only exact "0" forces scalar fallback even on AVX2 builds.
constexpr bool parse_ple_avx2_gather_env(const char* v) noexcept {
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        return false;
    }
    return true;
}

inline bool ple_avx2_gather_enabled() noexcept {
    return parse_ple_avx2_gather_env(std::getenv("STRATA_PLE_AVX2_GATHER"));
}

inline void ple_gather_dequant_q4_0(const uint8_t* embd_table,
                                    size_t row_bytes,
                                    const int32_t* token_ids,
                                    size_t num_tokens,
                                    size_t dim,
                                    const float* row_scales,
                                    float* out) noexcept {
    if constexpr (kHaveAvx2Fma) {
        if (ple_avx2_gather_enabled()) {
            t9::ple_gather_dequant_q4_0_avx2(embd_table, row_bytes, token_ids,
                                             num_tokens, dim, row_scales, out);
            return;
        }
    }
    t9::ple_gather_dequant_q4_0_scalar(embd_table, row_bytes, token_ids,
                                       num_tokens, dim, row_scales, out);
}

inline void ple_gather_dequant_iq4_nl(const uint8_t* embd_table,
                                      size_t row_bytes,
                                      const int32_t* token_ids,
                                      size_t num_tokens,
                                      size_t dim,
                                      const float* row_scales,
                                      float* out) noexcept {
    if constexpr (kHaveAvx2Fma) {
        if (ple_avx2_gather_enabled()) {
            t9::ple_gather_dequant_iq4_nl_avx2(embd_table, row_bytes, token_ids,
                                               num_tokens, dim, row_scales, out);
            return;
        }
    }
    t9::ple_gather_dequant_iq4_nl_scalar(embd_table, row_bytes, token_ids,
                                         num_tokens, dim, row_scales, out);
}

inline float cold_expert_dot_iq4nl_q8_0(const t9::block_iq4_nl_t* x,
                                        const t9::block_q8_0_t* y,
                                        size_t n_blocks) noexcept {
    if constexpr (kHaveAvx2Fma) {
        if (ple_avx2_gather_enabled()) {
            return t9::cold_expert_dot_iq4nl_q8_0_avx2(x, y, n_blocks);
        }
    }
    return t9::cold_expert_dot_iq4nl_q8_0_scalar(x, y, n_blocks);
}

}  // namespace strata::kernels::cpu::ple_bridge
