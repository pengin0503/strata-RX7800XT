#pragma once
#include "strata/kernels/kv_cold_q4.hpp"

namespace strata::kernels {
// Each 64-lane CTA owns a complete aligned group and a single K or V plane. Adjacent
// lanes form one byte; precisely one lane writes it. No atomics or inter-wave reads.
// Return the canonical expanded value for the live VRAM and prompt staging copies too.
__device__ __forceinline__ int8_t kv_cold_store(int8_t* base, KvColdSpan cold, uint64_t i, int8_t code) {
    if (!cold.contains(i)) {
        base[cold.offset(i)] = code;
        return code;
    }
    const int nibble = kv_q4_nibble(code);
#if defined(__HIPCC__)
    const int peer = __shfl_xor(nibble, 1, 32);
#else
    const int peer = __shfl_xor_sync(0xffffffffu, nibble, 1);
#endif
    if ((i & 1) == 0)
        reinterpret_cast<uint8_t*>(base)[cold.offset(i)] = kv_q4_pair(nibble, peer);
    return kv_q4_expand(nibble);
}
}  // namespace strata::kernels
