#pragma once
// Included only by wmma_gemm.cu, beside the S23 PFG reference.

namespace pfg {
template <bool SetPrio>
__global__ void __launch_bounds__(256, 1) kernel_shared_pair(
        const _Float16* __restrict__ X, const _Float16* __restrict__ gate, const _Float16* __restrict__ up,
        uint16_t* __restrict__ H, int M, int ldw) {
#if defined(__gfx1101__)
    if (M <= 0) return;
    using namespace strata::prefill::shared_pfg;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][2 * kN][LDK];
    static_assert(BM == kM && sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15;
    const int wm = wave & 1;
    const auto tile = block_origin(blockIdx.x, M);
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(tile.row + r, M - 1) * kInput + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const _Float16* w = weight_branch(r) ? up : gate;
        return *reinterpret_cast<const uint4*>(w + (size_t) (tile.feature + weight_feature(r)) * ldw + k0 + 8 * sq);
    };
    // Two projections x one 16-column tile per wave instead of two
    // tiles of one projection. The WMMA operand and K order are stock.
    f8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i][0] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        acc[i][1] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    }
    uint4 a0 = ldA(0, sr), a1 = ldA(0, sr + 64), b0 = ldB(0, sr), b1 = ldB(0, sr + 64);
    int buf = 0;
    auto stage = [&](int idx) {
        *reinterpret_cast<uint4*>(&sA[idx][sr][8 * sq]) = a0;
        *reinterpret_cast<uint4*>(&sA[idx][sr + 64][8 * sq]) = a1;
        *reinterpret_cast<uint4*>(&sB[idx][sr][8 * sq]) = b0;
        *reinterpret_cast<uint4*>(&sB[idx][sr + 64][8 * sq]) = b1;
    };
    stage(0);
    hip_lds_barrier();
#pragma unroll 1
    for (int k0 = 0; k0 < kInput; k0 += BK) {
        const bool more = k0 + BK < kInput;
        if (more) {
            a0 = ldA(k0 + BK, sr); a1 = ldA(k0 + BK, sr + 64);
            b0 = ldB(k0 + BK, sr); b1 = ldB(k0 + BK, sr + 64);
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const h16 g = load_vec16<h16>(&sB[buf][weight_stage_row(tid, false)][ks]);
            const h16 u = load_vec16<h16>(&sB[buf][weight_stage_row(tid, true)][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const h16 a = load_vec16<h16>(&sA[buf][64 * wm + 16 * i + l16][ks]);
                acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, g, acc[i][0]);
                acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, u, acc[i][1]);
            }
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            stage(buf ^ 1);
            hip_lds_barrier();
            buf ^= 1;
        }
    }
    const int n = tile.feature + output_feature(tid);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = tile.row + output_row(tid, i, e);
            if (m < M) {
                const float v = swiglu_value(acc[i][0][e], acc[i][1][e], [](float a) { return __expf(a); });
                const float safe = isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
                H[(size_t) m * kFeatures + n] = __half_as_ushort(__float2half_rn(safe));
            }
        }
#else
    (void) X; (void) gate; (void) up; (void) H; (void) M; (void) ldw;
    __builtin_trap();
#endif
}
}  // namespace pfg
