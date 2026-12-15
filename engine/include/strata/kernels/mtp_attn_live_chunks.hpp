// The MTP drafter attends over up to 32K cells in the stock profile.
// Cap the chunk-stage workgroup count independently of the capture's
// provisioned context; the existing merge still indexes a full-capacity image.
#pragma once

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_LIVE_CHUNK_HD __host__ __device__
#else
#define STRATA_LIVE_CHUNK_HD
#endif

namespace strata::kernels::mtp_attn_live {

inline constexpr int kCellsPerChunk = 64;
inline constexpr int kGroupBudget = 240;  // 4 workgroups/CU on the 60-CU RX 7800 XT

// Stock aliases the probability and V-scale scratch onto Q after
// scoring a single chunk. Successive chunks need Q to remain live.
template<int Heads, int HeadDim, int ScaleGroups>
struct alignas(16) QueryAndValueTiles {
    alignas(16) float query[Heads][HeadDim];
    alignas(16) float probabilities[kCellsPerChunk][Heads];
    alignas(16) float scales[ScaleGroups > 0 ? ScaleGroups : 1][kCellsPerChunk];
    STRATA_LIVE_CHUNK_HD constexpr auto score_rows() -> float (*)[Heads] { return probabilities; }
    STRATA_LIVE_CHUNK_HD constexpr auto scale_groups() -> float (*)[kCellsPerChunk] { return scales; }
};

STRATA_LIVE_CHUNK_HD constexpr int active_chunks(int width, int reserved) {
    if (width <= 0 || reserved <= 0) return 0;
    const int n = 1 + (width - 1) / kCellsPerChunk;
    return n < reserved ? n : reserved;
}

constexpr int grid_chunks(int reserved, int kv_heads) {
    if (reserved <= 0 || kv_heads <= 0) return 0;
    const int groups = kGroupBudget / kv_heads;
    return groups < 1 ? 1 : (groups < reserved ? groups : reserved);
}

}  // namespace strata::kernels::mtp_attn_live

#undef STRATA_LIVE_CHUNK_HD
