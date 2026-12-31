#pragma once
// Split part of wmma_gemm.cu: fused prefill WMMA GEMM kernels (namespace pfg).
// Included inside #if defined(STRATA_WMMA_GFX11) in wmma_gemm.cu.

namespace pfg {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef __bf16 hb16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef uint32_t hx_u4 __attribute__((ext_vector_type(4)));
constexpr int BM = 128, BK = 32, LDK = BK + kLdsPadHalf, GM = 8;

template <typename VecT, typename SrcT>
__device__ __forceinline__ VecT load_vec16(const SrcT* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(VecT, w);
}

__device__ __forceinline__ void grouped_tile_origin(int b, int M, int N, int bm, int bn, int& m0, int& n0) {
    const int num_m = (M + bm - 1) / bm;
    const int num_n = (N + bn - 1) / bn;
    const int group_tiles = GM * num_n;
    const int group = b / group_tiles;
    const int first_m = group * GM;
    const int gsize = max(1, min(GM, num_m - first_m));
    const int rem = b - group * group_tiles;
    m0 = (first_m + rem % gsize) * bm;
    n0 = (rem / gsize) * bn;
}

template <int TN, bool NtStore = false>
__device__ __forceinline__ void store_acc_grid(const f8 (&acc)[4][TN], float* __restrict__ Y,
                                               int m0, int n0, int M, int N, int ldy,
                                               int wm, int wn, int WN, int l16, int hi, int accumulate) {
    if (m0 + 64 * wm + 63 < M && n0 + WN * wn + 16 * TN - 1 < N) {
        const int64_t base_m = m0 + 64 * wm + hi;
        const int64_t base_n = n0 + WN * wn + l16;
        const int64_t s2 = (int64_t) ldy * 2;
        if (!accumulate) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* row = Y + (base_m + 16 * i) * ldy + base_n;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        if constexpr (NtStore) {
                            __builtin_nontemporal_store(acc[i][j][e], &row[16 * j]);
                        } else {
                            row[16 * j] = acc[i][j][e];
                        }
                    }
                    row += s2;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float* row = Y + (base_m + 16 * i) * ldy + base_n;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
#pragma unroll
                    for (int j = 0; j < TN; ++j) row[16 * j] += acc[i][j][e];
                    row += s2;
                }
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
}

template <int BN, int WN, bool SetPrio = false>
__global__ void __launch_bounds__(256, 1) kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                 float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                 int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int TN = WN / 16, NB = BN / 64;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra0 = ldA(0, sr), ra1 = ldA(0, sr + 64), rb0 = ldB(0, sr), rb1 = ldB(0, sr + 64), rb2 = rb0, rb3 = rb0;
    if constexpr (NB > 2) { rb2 = ldB(0, sr + 128); rb3 = ldB(0, sr + 192); }
    int buf = 0;
    auto store_stage = [&](int b_idx) {
        *reinterpret_cast<uint4*>(&sA[b_idx][sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[b_idx][sr + 64][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[b_idx][sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[b_idx][sr + 64][8 * sq]) = rb1;
        if constexpr (NB > 2) {
            *reinterpret_cast<uint4*>(&sB[b_idx][sr + 128][8 * sq]) = rb2;
            *reinterpret_cast<uint4*>(&sB[b_idx][sr + 192][8 * sq]) = rb3;
        }
    };
    store_stage(0);
    hip_lds_barrier();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            ra0 = ldA(k0 + BK, sr); ra1 = ldA(k0 + BK, sr + 64); rb0 = ldB(k0 + BK, sr); rb1 = ldB(k0 + BK, sr + 64);
            if constexpr (NB > 2) { rb2 = ldB(k0 + BK, sr + 128); rb3 = ldB(k0 + BK, sr + 192); }
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 a[4], bb[TN];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = load_vec16<h16>(&sA[buf][64 * wm + 16 * i + l16][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = load_vec16<h16>(&sB[buf][WN * wn + 16 * j + l16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            const int nb = buf ^ 1;
            store_stage(nb);
            hip_lds_barrier();
            buf = nb;
        }
    }
    store_acc_grid<TN>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

template <bool SetPrio = false, bool NtStore = false>
__global__ void __launch_bounds__(256, 1) kernel_bk64(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                      float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                      int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_bk64 LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = load_vec16<h16>(&sA[ar][ks]), a1 = load_vec16<h16>(&sA[ar + 16][ks]),
                      a2 = load_vec16<h16>(&sA[ar + 32][ks]), a3 = load_vec16<h16>(&sA[ar + 48][ks]);
            const h16 b0 = load_vec16<h16>(&sB[br][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b0, acc[2][0]);
            acc[3][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b0, acc[3][0]);
            const h16 b1 = load_vec16<h16>(&sB[br + 16][ks]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b1, acc[2][1]);
            acc[3][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b1, acc[3][1]);
            const h16 b2 = load_vec16<h16>(&sB[br + 32][ks]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b2, acc[2][2]);
            acc[3][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b2, acc[3][2]);
            const h16 b3 = load_vec16<h16>(&sB[br + 48][ks]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
            acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b3, acc[2][3]);
            acc[3][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b3, acc[3][3]);
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    store_acc_grid<4, NtStore>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

// Track 4 (Session 11 Part 15, opt-in STRATA_PF_FUSE_QKVZ=1):
// Unified dual-output N0+N1 tile dispatch over a single activation read X.
// Routes uniform CTA tiles with n0 < N0 to (W0, Y0) and n0 >= N0 to (W1, Y1).
// Requires N0 % BN == 0 so every block stays purely on one operand pair with
// zero per-row branch divergence, zero extra VGPRs in the hot K-loop, and SCR=0.
struct DualNRoute {
    int n0_local;
    int N_local;
    int rhs_idx;
};

__host__ __device__ __forceinline__ DualNRoute dual_n_route_tile(int n0_global, int N0, int N1) {
    if (n0_global < N0) return DualNRoute{n0_global, N0, 0};
    return DualNRoute{n0_global - N0, N1, 1};
}

template <bool SetPrio = false>
__global__ void __launch_bounds__(256, 1) kernel_bk64_dual_n(
    const _Float16* __restrict__ X, int ldx,
    const _Float16* __restrict__ W0, int ldw0, float* __restrict__ Y0, int N0, int ldy0,
    const _Float16* __restrict__ W1, int ldw1, float* __restrict__ Y1, int N1, int ldy1,
    int M, int K, int accumulate) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0 || N0 <= 0 || N1 <= 0 || K <= 0) return;
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_bk64_dual_n LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0_global = 0;
    grouped_tile_origin(blockIdx.x, M, N0 + N1, BM, BN, m0, n0_global);
    const DualNRoute route = dual_n_route_tile(n0_global, N0, N1);
    const _Float16* __restrict__ W = route.rhs_idx ? W1 : W0;
    float* __restrict__ Y = route.rhs_idx ? Y1 : Y0;
    const int N = route.N_local;
    const int n0 = route.n0_local;
    const int ldw = route.rhs_idx ? ldw1 : ldw0;
    const int ldy = route.rhs_idx ? ldy1 : ldy0;
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = load_vec16<h16>(&sA[ar][ks]), a1 = load_vec16<h16>(&sA[ar + 16][ks]),
                      a2 = load_vec16<h16>(&sA[ar + 32][ks]), a3 = load_vec16<h16>(&sA[ar + 48][ks]);
            const h16 b0 = load_vec16<h16>(&sB[br][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b0, acc[2][0]);
            acc[3][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b0, acc[3][0]);
            const h16 b1 = load_vec16<h16>(&sB[br + 16][ks]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b1, acc[2][1]);
            acc[3][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b1, acc[3][1]);
            const h16 b2 = load_vec16<h16>(&sB[br + 32][ks]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b2, acc[2][2]);
            acc[3][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b2, acc[3][2]);
            const h16 b3 = load_vec16<h16>(&sB[br + 48][ks]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
            acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b3, acc[2][3]);
            acc[3][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b3, acc[3][3]);
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    store_acc_grid<4>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

// Wave 4D-1 + 4E-7: Grouped MoE FP16 WMMA PFG GEMM (128x256x64, 55,296 B LDS, VGPR=250, SCR=0).
// Runs up to StrataPfGemmGroupedDesc::kMaxTasks dequantized experts in one launch for full 60-CU utilization.
template <bool NtStore = false>
__global__ void __launch_bounds__(256, 1) kernel_bk64_grouped(StrataPfGemmGroupedDesc desc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int gbid = blockIdx.x;
    int ti = 0;
    while (ti + 1 < desc.n_tasks && gbid >= desc.t[ti + 1].tile_start) ++ti;
    const StrataPfGemmGroupedTask tk = desc.t[ti];
    const int lb = gbid - tk.tile_start;
    if (lb < 0 || lb >= tk.tile_count) return;
    const int M = tk.M, N = desc.N, K = desc.K;
    if (M <= 0 || N <= 0 || K <= 0) return;
    const _Float16* __restrict__ X = reinterpret_cast<const _Float16*>(tk.X);
    const _Float16* __restrict__ W = reinterpret_cast<const _Float16*>(tk.W);
    float* __restrict__ Y = tk.Y;

    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_bk64_grouped LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(lb, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * K + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * K + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = load_vec16<h16>(&sA[ar][ks]), a1 = load_vec16<h16>(&sA[ar + 16][ks]),
                      a2 = load_vec16<h16>(&sA[ar + 32][ks]), a3 = load_vec16<h16>(&sA[ar + 48][ks]);
            const h16 b0 = load_vec16<h16>(&sB[br][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[2][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b0, acc[2][0]);
            acc[3][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b0, acc[3][0]);
            const h16 b1 = load_vec16<h16>(&sB[br + 16][ks]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[2][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b1, acc[2][1]);
            acc[3][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b1, acc[3][1]);
            const h16 b2 = load_vec16<h16>(&sB[br + 32][ks]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[2][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b2, acc[2][2]);
            acc[3][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b2, acc[3][2]);
            const h16 b3 = load_vec16<h16>(&sB[br + 48][ks]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
            acc[2][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b3, acc[2][3]);
            acc[3][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b3, acc[3][3]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    store_acc_grid<4, NtStore>(acc, Y, m0, n0, M, N, N, wm, wn, WN, l16, hi, 0);
#else
    (void) desc;
#endif
}

// Wave 4F-A (100% universal MoE grouped GEMM, 2 WG/CU on gfx1101):
// 64x128x64 tile fits 27,648 B LDS (<= 32 KiB/WG -> 2 WG/CU = 120 concurrent WGs on 60 CUs),
// halving MoE M-padding waste and tail-wave idle on power-law MoE batches (1.08x-1.31x, max_diff=0.0).
template <bool NtStore = true>
__global__ void __launch_bounds__(256, 2) kernel_bk64_grouped_64x128(StrataPfGemmGroupedDesc desc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM64 = 64, BN128 = 128, WN32 = 32, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) _Float16 sA[BM64][LDK64];
    __shared__ __align__(16) _Float16 sB[BN128][LDK64];
    static_assert(2 * (sizeof(sA) + sizeof(sB)) <= kGfx1101LdsMaxBytes,
                  "pfg::kernel_bk64_grouped_64x128 must fit 2 WG/CU in gfx1101 64 KiB LDS");
    const int gb = (int) blockIdx.x;
    int ti = 0;
    while (ti + 1 < desc.n_tasks && gb >= desc.t[ti].tile_start + desc.t[ti].tile_count) ++ti;
    const auto& tk = desc.t[ti];
    const int lb = gb - tk.tile_start;
    const int M = tk.M, N = desc.N, K = desc.K;
    if (M <= 0 || N <= 0 || K <= 0 || lb < 0 || lb >= tk.tile_count) return;
    const _Float16* __restrict__ X = reinterpret_cast<const _Float16*>(tk.X);
    const _Float16* __restrict__ W = reinterpret_cast<const _Float16*>(tk.W);
    float* __restrict__ Y = tk.Y;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(lb, M, N, BM64, BN128, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * K + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * K + k0 + 8 * sq);
    };
    uint4 ra0, ra1, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };
    f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 32 * wm + l16, br = WN32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = load_vec16<h16>(&sA[ar][ks]), a1 = load_vec16<h16>(&sA[ar + 16][ks]);
            const h16 b0 = load_vec16<h16>(&sB[br][ks]), b1 = load_vec16<h16>(&sB[br + 16][ks]);
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    if (m0 + 32 * wm + 31 < M && n0 + WN32 * wn + 31 < N) {
        const int64_t base_m = m0 + 32 * wm + hi;
        const int64_t base_n = n0 + WN32 * wn + l16;
        const int64_t s2 = (int64_t) N * 2;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float* row = Y + (base_m + 16 * i) * N + base_n;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                if constexpr (NtStore) {
                    __builtin_nontemporal_store(acc[i][0][e], &row[0]);
                    __builtin_nontemporal_store(acc[i][1][e], &row[16]);
                } else {
                    row[0]  = acc[i][0][e];
                    row[16] = acc[i][1][e];
                }
                row += s2;
            }
        }
        return;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + WN32 * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * N + n;
                    if constexpr (NtStore) __builtin_nontemporal_store(acc[i][j][e], y);
                    else *y = acc[i][j][e];
                }
            }
        }
#else
    (void) desc;
#endif
}

__global__ void __launch_bounds__(256, 1) kernel_hcdown(const uint16_t* __restrict__ X, int ldx,
                                                        const uint16_t* __restrict__ Wd, const uint16_t* __restrict__ Wi,
                                                        int nd, int ni, float* __restrict__ lo, float* __restrict__ inj,
                                                        int M, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 128, WN = 32, TN = 2, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcdown LDS exceeds gfx1101 64 KiB/CU");
    const int N = nd + ni;
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        const uint16_t* row = n < nd ? Wd + (size_t) n * K : Wi + (size_t) (n - nd) * K;
        return *reinterpret_cast<const uint4*>(row + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]), b1 = load_vec16<hb16>(&sB[br + 16][ks]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_bf16_w32(a0, b0, acc[0][0]);
            acc[1][0] = wmma_bf16_w32(a1, b0, acc[1][0]);
            acc[2][0] = wmma_bf16_w32(a2, b0, acc[2][0]);
            acc[3][0] = wmma_bf16_w32(a3, b0, acc[3][0]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][1] = wmma_bf16_w32(a0, b1, acc[0][1]);
            acc[1][1] = wmma_bf16_w32(a1, b1, acc[1][1]);
            acc[2][1] = wmma_bf16_w32(a2, b1, acc[2][1]);
            acc[3][1] = wmma_bf16_w32(a3, b1, acc[3][1]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    if (n < nd) lo[(size_t) m * nd + n] = acc[i][j][e];
                    else inj[(size_t) m * ni + (n - nd)] = acc[i][j][e];
                }
            }
        }
#endif
}

constexpr int HX_N = 320, HX_BN = 160, HX_BM = 96, HX_BK = 64, HX_LDK = HX_BK + kLdsPadHalf, HX_NT = 192, HX_K = 10240;

template <int HX_N_T, int HX_BN_T, int HX_K_T>
__global__ void __launch_bounds__(HX_NT, 1) kernel_hcd_exact(const uint16_t* __restrict__ X, int ldx,
                                                             const uint16_t* __restrict__ W, float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0) return;
    constexpr int K = HX_K_T, BN = HX_BN_T, BMT = HX_BM, BK = HX_BK, NT = HX_NT;
    static_assert(HX_N_T == 2 * BN && BN % 32 == 0 && K % BK == 0 && BN * 8 <= NT * 7,
                  "pfg::kernel_hcd_exact tile geometry mismatch");
    constexpr int NW = BN / 32;
    constexpr bool HAS_RB6 = (BN * 8 > NT * 6);
    __shared__ __align__(16) uint16_t sA[BMT][HX_LDK];
    __shared__ __align__(16) uint16_t sB[BN][HX_LDK];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcd_exact LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave % 3, wn = wave / 3, nbase = BN * (blockIdx.x & 1);
    const int tt = blockIdx.x >> 1, m0 = tt * BMT;
    constexpr int nslab = K / BK;
    const int rot = (2 * (tt & 31)) % nslab;
    hx_u4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6;
#define HX_LDA(v, i) { const int idx = tid + NT * (i), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * q); }
#define HX_LDB(v, i) { const int idx = min(tid + NT * (i), BN * 8 - 1), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(W + (size_t) (nbase + r) * K + k0 + 8 * q); }
#define HX_STA(v, i) { const int idx = tid + NT * (i); *reinterpret_cast<hx_u4*>(&sA[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_STB(v, i) { const int idx = tid + NT * (i); if (idx < BN * 8) *reinterpret_cast<hx_u4*>(&sB[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_LOAD(k0v) { const int k0 = (k0v); HX_LDA(ra0, 0) HX_LDA(ra1, 1) HX_LDA(ra2, 2) HX_LDA(ra3, 3) HX_LDB(rb0, 0) HX_LDB(rb1, 1) HX_LDB(rb2, 2) HX_LDB(rb3, 3) HX_LDB(rb4, 4) HX_LDB(rb5, 5) if constexpr (HAS_RB6) { HX_LDB(rb6, 6) } }
#define HX_STORE() { HX_STA(ra0, 0) HX_STA(ra1, 1) HX_STA(ra2, 2) HX_STA(ra3, 3) HX_STB(rb0, 0) HX_STB(rb1, 1) HX_STB(rb2, 2) HX_STB(rb3, 3) HX_STB(rb4, 4) HX_STB(rb5, 5) if constexpr (HAS_RB6) { HX_STB(rb6, 6) } }
    f8 acc[2][NW];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NW; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    HX_LOAD(rot * BK);
    HX_STORE();
    hip_lds_barrier();
    const int ar = 32 * wm + l16, br = (16 * NW) * wn + l16;
    for (int s = 0; s < nslab; ++s) {
        const bool more = s + 1 < nslab;
        if (more) HX_LOAD(((s + 1 + rot) % nslab) * BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]);
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const hb16 bj = load_vec16<hb16>(&sB[br + 16 * j][ks]);
                acc[0][j] = wmma_bf16_w32(a0, bj, acc[0][j]);
                acc[1][j] = wmma_bf16_w32(a1, bj, acc[1][j]);
            }
        }
        if (more) {
            hip_lds_barrier();
            HX_STORE();
            hip_lds_barrier();
        }
    }
#undef HX_LDA
#undef HX_LDB
#undef HX_STA
#undef HX_STB
#undef HX_LOAD
#undef HX_STORE
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int n = nbase + (16 * NW) * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) Y[(size_t) m * HX_N_T + n] = acc[i][j][e];
            }
        }
#endif
}

template <bool OUT_F16>
__global__ void __launch_bounds__(256, 1) kernel_hcdown_silu(const uint16_t* __restrict__ X, int ldx,
                                                             const uint16_t* __restrict__ Wd,
                                                             const uint16_t* __restrict__ Wi, int nd, int ni,
                                                             uint16_t* __restrict__ lo16, float* __restrict__ inj,
                                                             int M, int K, float inv_hc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 128, WN = 32, TN = 2, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcdown_silu LDS exceeds gfx1101 64 KiB/CU");
    const int N = nd + ni;
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        const uint16_t* row = n < nd ? Wd + (size_t) n * K : Wi + (size_t) (n - nd) * K;
        return *reinterpret_cast<const uint4*>(row + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]), b1 = load_vec16<hb16>(&sB[br + 16][ks]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_bf16_w32(a0, b0, acc[0][0]);
            acc[1][0] = wmma_bf16_w32(a1, b0, acc[1][0]);
            acc[2][0] = wmma_bf16_w32(a2, b0, acc[2][0]);
            acc[3][0] = wmma_bf16_w32(a3, b0, acc[3][0]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][1] = wmma_bf16_w32(a0, b1, acc[0][1]);
            acc[1][1] = wmma_bf16_w32(a1, b1, acc[1][1]);
            acc[2][1] = wmma_bf16_w32(a2, b1, acc[2][1]);
            acc[3][1] = wmma_bf16_w32(a3, b1, acc[3][1]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    const float v = acc[i][j][e];
                    if (n < nd) {
                        const float x = v * inv_hc;
                        const float s = (x < -88.0f) ? 0.0f : x / (1.0f + __expf(-x));
                        if constexpr (OUT_F16) {
                            const float sc = isnan(s) ? s : fminf(fmaxf(s, -65504.0f), 65504.0f);
                            lo16[(size_t) m * nd + n] = __half_as_ushort(__float2half_rn(sc));
                        } else {
                            uint32_t u = __float_as_uint(s);
                            if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                                lo16[(size_t) m * nd + n] = 0x7FC0u;
                            } else {
                                u += 0x7FFFu + ((u >> 16) & 1u);
                                lo16[(size_t) m * nd + n] = static_cast<uint16_t>(u >> 16);
                            }
                        }
                    } else {
                        inj[(size_t) m * ni + (n - nd)] = v;
                    }
                }
            }
        }
#endif
}

// Wave 4F-A2 (shape-generic, 100% BIT-EXACT lo16 & inj = 0.0e+00): BM=64, BN=256 folded HC down+SiLU+inject.
// For nd in [192..256] or nd % 256 == 0 and 0 <= ni <= 16, eliminates the wasted tail N-tile AND reads X once
// (vs 2-3x), using waves 0..3 in exact sequential ks order for inj (zero epilogue barrier, zero s_inj aliasing)
// and optional NT load on X to keep Wd in 64 MiB MALL (-18.2% on M=15500 K=8192 nd=256 ni=4).
template <bool OUT_F16, bool NT_X>
__global__ void __launch_bounds__(256, 1) kernel_hcdown_silu_fold_64x256(
    const uint16_t* __restrict__ X, int ldx, const uint16_t* __restrict__ Wd,
    const uint16_t* __restrict__ Wi, int nd, int ni,
    uint16_t* __restrict__ lo16, float* __restrict__ inj, int M, int K, float inv_hc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BM64 = 64, BN = 256, WN = 64, TN = 4, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM64][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    __shared__ __align__(16) uint16_t sBi[16][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) + sizeof(sBi) <= kGfx1101LdsMaxBytes,
                  "pfg::kernel_hcdown_silu_fold_64x256 LDS exceeds gfx1101 64 KiB/CU");
    if (M <= 0 || nd <= 0 || K <= 0) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, nd, BM64, BN, m0, n0);
    const bool do_inj = (n0 == 0 && ni > 0);
    const bool wave_inj = do_inj && (wave < 4);
    const int sr = tid >> 3, sq = tid & 7;
    using u4v = uint32_t __attribute__((ext_vector_type(4)));
    auto ldA = [&](int k0, int r) -> uint4 {
        const void* p = X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq;
        if constexpr (NT_X) {
            const u4v v = __builtin_nontemporal_load(reinterpret_cast<const u4v*>(p));
            return make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            return *reinterpret_cast<const uint4*>(p);
        }
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, nd - 1);
        return *reinterpret_cast<const uint4*>(Wd + (size_t) n * K + k0 + 8 * sq);
    };
    auto ldBi = [&](int k0) -> uint4 {
        if (do_inj && sr < 16) {
            const int n = min(sr, ni - 1);
            return *reinterpret_cast<const uint4*>(Wi + (size_t) n * K + k0 + 8 * sq);
        }
        return make_uint4(0, 0, 0, 0);
    };
    uint4 ra0, ra1, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7, rbi;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32);
        rb0 = ldB(k0, sr);       rb1 = ldB(k0, sr + 32);  rb2 = ldB(k0, sr + 64);  rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
        rbi = ldBi(k0);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0;       *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2;  *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
        if (do_inj && sr < 16) *reinterpret_cast<uint4*>(&sBi[sr][8 * sq]) = rbi;
    };
    f8 acc[2][TN];
    f8 acc_i = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 32 * wm + l16, br = WN * wn + l16;
    const int ari = 16 * wave + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]);
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]), b1 = load_vec16<hb16>(&sB[br + 16][ks]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][0] = wmma_bf16_w32(a0, b0, acc[0][0]); acc[1][0] = wmma_bf16_w32(a1, b0, acc[1][0]);
            acc[0][1] = wmma_bf16_w32(a0, b1, acc[0][1]); acc[1][1] = wmma_bf16_w32(a1, b1, acc[1][1]);
            const hb16 b2 = load_vec16<hb16>(&sB[br + 32][ks]), b3 = load_vec16<hb16>(&sB[br + 48][ks]);
            __builtin_amdgcn_sched_barrier(0);
            acc[0][2] = wmma_bf16_w32(a0, b2, acc[0][2]); acc[1][2] = wmma_bf16_w32(a1, b2, acc[1][2]);
            acc[0][3] = wmma_bf16_w32(a0, b3, acc[0][3]); acc[1][3] = wmma_bf16_w32(a1, b3, acc[1][3]);
            if (wave_inj) {
                const hb16 ai = load_vec16<hb16>(&sA[ari][ks]);
                const hb16 bi = load_vec16<hb16>(&sBi[l16][ks]);
                acc_i = wmma_bf16_w32(ai, bi, acc_i);
            }
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= nd) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    const float x = acc[i][j][e] * inv_hc;
                    const float s = (x < -88.0f) ? 0.0f : x / (1.0f + __expf(-x));
                    if constexpr (OUT_F16) {
                        const float sc = isnan(s) ? s : fminf(fmaxf(s, -65504.0f), 65504.0f);
                        lo16[(size_t) m * nd + n] = __half_as_ushort(__float2half_rn(sc));
                    } else {
                        uint32_t u = __float_as_uint(s);
                        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                            lo16[(size_t) m * nd + n] = 0x7FC0u;
                        } else {
                            u += 0x7FFFu + ((u >> 16) & 1u);
                            lo16[(size_t) m * nd + n] = static_cast<uint16_t>(u >> 16);
                        }
                    }
                }
            }
        }
    if (wave_inj && l16 < ni) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 16 * wave + 2 * e + hi;
            if (m < M) inj[(size_t) m * ni + l16] = acc_i[e];
        }
    }
#endif
}

// RDNA3 (gfx1101) BF16 WMMA PFG GEMM (BK=64) covering N=64..8192 (router, QSA indexer, PLE) at 55-65 TFLOPS,
// replacing slow rocBLAS MT64x32x8 (~7.4 TFLOPS) fallbacks.
template <int BN, int WN, int MinBlks = 1>
__global__ void __launch_bounds__(256, MinBlks) kernel_bf16_bk64(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
    int M, int N, int K, int ldy, int accumulate, int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0 || N <= 0 || K <= 0) return;
    constexpr int TN = WN / 16, NB = BN / 32, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    static_assert(BN == 64 || BN == 128 || BN == 256, "kernel_bf16_bk64 BN must be 64, 128, or 256");
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_bf16_bk64 LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra[4], rb[NB];
    auto load = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) ra[i] = ldA(k0, sr + 32 * i);
#pragma unroll
        for (int i = 0; i < NB; ++i) rb[i] = ldB(k0, sr + 32 * i);
    };
    auto store = [&]() {
#pragma unroll
        for (int i = 0; i < 4; ++i) *reinterpret_cast<uint4*>(&sA[sr + 32 * i][8 * sq]) = ra[i];
#pragma unroll
        for (int i = 0; i < NB; ++i) *reinterpret_cast<uint4*>(&sB[sr + 32 * i][8 * sq]) = rb[i];
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const hb16 bj = load_vec16<hb16>(&sB[br + 16 * j][ks]);
                acc[0][j] = wmma_bf16_w32(a0, bj, acc[0][j]);
                acc[1][j] = wmma_bf16_w32(a1, bj, acc[1][j]);
                acc[2][j] = wmma_bf16_w32(a2, bj, acc[2][j]);
                acc[3][j] = wmma_bf16_w32(a3, bj, acc[3][j]);
            }
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    store_acc_grid<TN>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

// Paired GDN a/b BF16 WMMA kernel: Y[t, 0..31] = X[t] . A^T, Y[t, 32..63] = X[t] . B^T (K=2048).
// 27 KiB LDS -> 2 WG/CU (8 waves/SIMD) on gfx1101, replacing scalar narrow_gsu3<2048, 64>.
__global__ void __launch_bounds__(256, 2) kernel_gdn_ab_wmma(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    if (M <= 0) return;
    constexpr int K = 2048, BN = 64, WN = 16, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(2 * (sizeof(sA) + sizeof(sB)) <= kGfx1101LdsMaxBytes, "kernel_gdn_ab_wmma must fit 2 WG/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    const int m0 = (int) blockIdx.x * BM;
    const int sr = tid >> 3, sq = tid & 7;
    uint4 ra0, ra1, ra2, ra3, rb0, rb1;
    auto load = [&](int k0) {
        ra0 = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + sr,      M - 1) * K + k0 + 8 * sq);
        ra1 = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + sr + 32, M - 1) * K + k0 + 8 * sq);
        ra2 = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + sr + 64, M - 1) * K + k0 + 8 * sq);
        ra3 = *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + sr + 96, M - 1) * K + k0 + 8 * sq);
        rb0 = *reinterpret_cast<const uint4*>(A + (size_t) sr * K + k0 + 8 * sq);
        rb1 = *reinterpret_cast<const uint4*>(B + (size_t) sr * K + k0 + 8 * sq);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq])      = ra0;
        *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2;
        *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq])      = rb0;
        *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
    };
    f8 acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]);
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]),      a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
            acc[0] = wmma_bf16_w32(a0, b0, acc[0]);
            acc[1] = wmma_bf16_w32(a1, b0, acc[1]);
            acc[2] = wmma_bf16_w32(a2, b0, acc[2]);
            acc[3] = wmma_bf16_w32(a3, b0, acc[3]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    const int n = WN * wn + l16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
            if (m < M) Y[(size_t) m * 64 + n] = acc[i][e];
        }
    }
#endif
}

// RDNA3 (gfx1101) BF16 N=1 batched dot-product kernel (Lean 4 Theorem 57):
// Replaces rocblas_gemvt_kernel (eliminating 34.8 ms first-layer rocBLAS JIT + 5.3 ms GPU -> ~1.5 ms)
// for shared_expert_gate (M x 1 x K, K % 256 == 0, K <= 16384).
// 8 Wave32s/block = 8 rows/block, LDS caches w[0..K-1] once per block via uint4 (8 BF16s/load).
__global__ void __launch_bounds__(256, 4) kernel_bf16_n1(
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
    int M, int K, int ldx, int ldy, int accumulate) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    extern __shared__ __align__(16) uint4 sw_u4[];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int k_u4 = K >> 3;
    const uint4* wu4 = reinterpret_cast<const uint4*>(W);
    for (int c = tid; c < k_u4; c += 256) sw_u4[c] = wu4[c];
    hip_lds_barrier();
    const int row = (int) blockIdx.x * 8 + wave;
    if (row >= M) return;
    const uint4* xu4 = reinterpret_cast<const uint4*>(X + (size_t) row * ldx);
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane; c < k_u4; c += 32) {
        const uint4 xv = xu4[c];
        const uint4 wv = sw_u4[c];
        acc0 = fmaf(__uint_as_float(xv.x << 16), __uint_as_float(wv.x << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.x & 0xFFFF0000u), __uint_as_float(wv.x & 0xFFFF0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.y << 16), __uint_as_float(wv.y << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.y & 0xFFFF0000u), __uint_as_float(wv.y & 0xFFFF0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.z << 16), __uint_as_float(wv.z << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.z & 0xFFFF0000u), __uint_as_float(wv.z & 0xFFFF0000u), acc1);
        acc0 = fmaf(__uint_as_float(xv.w << 16), __uint_as_float(wv.w << 16), acc0);
        acc1 = fmaf(__uint_as_float(xv.w & 0xFFFF0000u), __uint_as_float(wv.w & 0xFFFF0000u), acc1);
    }
    float sum = acc0 + acc1;
    // Wave32 butterfly reduction
    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum, 8, 32);
    sum += __shfl_xor(sum, 4, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    if (lane == 0) {
        float* dst = Y + (size_t) row * ldy;
        *dst = accumulate ? (*dst + sum) : sum;
    }
#endif
}
}  // namespace pfg
