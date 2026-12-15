#pragma once
#include <cstdint>

namespace strata::kernels {

// The previous copy zeroed GPU-owned rows, then added their hit output.
// Preserve that rounded +0 (including signed zero) and never read the
// non-owning source. The caller has already acquired the CPU doorbell.
template<class V>
#if defined(__HIPCC__) || defined(__CUDACC__)
__host__ __device__
#endif
inline V moe_rank_source(bool hit, const V* cpu, const V* gpu, int64_t at) {
    if (!hit) return cpu[at];
    V v = gpu[at];
    v.x = 0.0f + v.x;
    v.y = 0.0f + v.y;
    v.z = 0.0f + v.z;
    v.w = 0.0f + v.w;
    return v;
}

} // namespace strata::kernels
