// SPDX-License-Identifier: MIT
#pragma once
// Included after the HIP kernel symbols (or their tagged host test stand-ins).
// Explicit parity launches must never consult the NC=4 override. Resolve it
// once so lane-cell precedence and the final kernel selection always agree.
inline bool qsa_use_rdna3_dpp(int kernel) {
    return kernel < 0 && rdna3_dpp_attn();
}

#define STRATA_ATTN_CHUNK_SEL_NT(M, PRE, PL, NT, DPP) \
    ((DPP) ? attn_chunk_kernel_pre75<M, 4, true, NT> : \
     (PRE) ? attn_chunk_kernel_pre75<M, 8, true, NT> : \
     (PL) ? attn_chunk_kernel<M, false, false, false, true, NT> : \
            attn_chunk_kernel<M, false, false, false, false, NT>)

// Lane-cell changes the score reduction, not the KV cache policy.
#define STRATA_ATTN_LANE_SEL(M, NT) \
    ((NT) ? attn_chunk_kernel<M, true, false, false, false, true> : attn_chunk_kernel<M, true>)
