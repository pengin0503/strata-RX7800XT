// Opt-in MTP schedule in its own TU so it cannot perturb the compiler's
// register allocation or instruction scheduling of the stock QSA kernels.
#include "strata/kernels/qsa_decode_attn.hpp"
#include <cuda_runtime.h>

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/mtp_attn_live_chunks.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"
#include "strata/kernels/qsa_page_candidates.hpp"
#include <cuda_fp16.h>
#include <cfloat>
#include <type_traits>

namespace strata::kernels {
namespace {
constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(G % 4 == 0 && G <= 16 && HD == strata::core::kCompiledGeometry.head_dim);
constexpr int CHUNK = 64, THREADS = 256, WARPS = THREADS / 32;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
#if defined(__gfx1101__)
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(T, B) __launch_bounds__((T), (B))
#else
#define STRATA_QSA_ATTN_LAUNCH_BOUNDS(T, B) __launch_bounds__((T))
#endif
#include "qsa_decode_attn_kernels.cuh"
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
template <int KV_MODE, bool NT_KV>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2)
mtp_attn_live_chunk_kernel(const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* step,
                           int n_kv_heads, int page_size, float scale, float* part_acc,
                           float* part_m, float* part_l, int n_chunks) {
    static_assert(CHUNK == mtp_attn_live::kCellsPerChunk);
    constexpr bool LANE_CELL = false, kSqSwizzle = true, REDUCE12 = false;
    constexpr int VScales = (KV_MODE == 1) ? (HD / KV_Q8_GROUP) : ((KV_MODE >= 2) ? (HD / QK4_0) : 0);
    __shared__ __align__(16) mtp_attn_live::QueryAndValueTiles<G, HD, VScales> tiles;
    auto& sq = tiles.query;
    __shared__ __align__(16) float sp[G][CHUNK + 1];
    __shared__ __align__(16) long long srow[CHUNK];
    static_assert(sizeof(tiles) + sizeof(sp) + sizeof(srow) <= kGfx1101MaxLdsBytes);
    const int width = __ldg(step + kStepWidth);
    const int live = mtp_attn_live::active_chunks(width, n_chunks);
    const int first = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int stride = (int) gridDim.x;
    for (int chunk = first; chunk < live; chunk += stride) {
        int t = (int) threadIdx.x;
#if defined(__HIP_DEVICE_COMPILE__)
        // Keep the many thread-relative LDS/global addresses local to this
        // iteration. LLVM otherwise hoists them all, nearly doubling VGPR
        // lifetimes for the duration of the tile. This emits no operation.
        asm volatile("" : "+v"(t));
#endif
        const int lane = t & 31, warp = t >> 5;
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, width - c0);
        const int slot = kvh * n_chunks + chunk;
        if (chunk == first) {
            stage_q_and_srow<kSqSwizzle>(q, p, ids, kvh, n_kv_heads, page_size, c0, n_here, t, sq, srow);
        } else {
#include "qsa_decode_attn_cell_rows.inl"
        }
#define STRATA_MTP_PRESERVE_QUERY_TILE 1
#include "qsa_decode_attn_chunk_math.inl"
#undef STRATA_MTP_PRESERVE_QUERY_TILE
        // The next pass overwrites scores, cell rows and value scales. Wait
        // for their last reader before reusing LDS. sq is read-only in math.
        if (chunk + stride < live) STRATA_HIP_LDS_BARRIER();
    }
}
#endif

#undef STRATA_QSA_ATTN_LAUNCH_BOUNDS
}  // namespace

void launch_mtp_attn_live_chunks(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                 const int32_t* step, const QsaShapes& s, float scale,
                                 float* part_acc, float* part_m, float* part_l,
                                 int n_chunks, int groups, int kv_mode, bool nt_kv, void* stream) {
    if (!q || !pools.page_table || !ids || !step || !part_acc || !part_m || !part_l ||
        groups <= 0 || s.n_head_kv <= 0 || s.n_head_kv > 65535 || s.page_size <= 0 ||
        n_chunks <= 0 || kv_mode < 0 || kv_mode > 4) {
        std::fprintf(stderr, "launch_mtp_attn_live_chunks: invalid arguments\n");
        std::exit(1);
    }
    const dim3 grid((unsigned) groups, (unsigned) s.n_head_kv, 1);
    auto launch = [&](auto tag) {
        constexpr int M = decltype(tag)::value;
        auto kernel = nt_kv ? mtp_attn_live_chunk_kernel<M, true> : mtp_attn_live_chunk_kernel<M, false>;
        kernel<<<grid, THREADS, 0, (cudaStream_t) stream>>>(q, pools, ids, step, (int) s.n_head_kv,
            (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks);
    };
    switch (kv_mode) {
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 1: launch(std::integral_constant<int, 1>{}); break;
        default: launch(std::integral_constant<int, 0>{}); break;
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "launch_mtp_attn_live_chunks: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace strata::kernels
#endif
