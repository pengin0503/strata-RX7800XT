#pragma once
// Split compilation unit part of mix_mad1_gfx1101.cu: Wave 4E+ batched prefill WMMA,
// router top-k, GPU router plan, BM64 template split, and LoRA prefill kernels.
// Included exclusively by mix_mad1_gfx1101.cu at file scope.

#include "strata/core/hipblaslt_algo_cache.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

#include <atomic>

namespace strata::kernels {

// ============================================================================
// Wave 4E: Batched Prefill helpers (dequant mix.mad1 -> BF16 for WMMA GEMM)
// ============================================================================
namespace {

__global__ void __launch_bounds__(256, 4)
mix_gather_rows_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int dim4) {
    const int row_out = static_cast<int>(blockIdx.y);
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d4 >= dim4) return;
    const int row_in = idx[row_out];
    if (row_in < 0) return;
    reinterpret_cast<float4*>(dst + static_cast<size_t>(row_out) * (dim4 << 2))[d4] =
        reinterpret_cast<const float4*>(src + static_cast<size_t>(row_in) * (dim4 << 2))[d4];
}

__global__ void __launch_bounds__(256, 4)
mix_scatter_add_weighted_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int dim) {
    const int row_in = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const int tok = tok_idx[row_in];
    const float w = weights[row_in];
    if (tok < 0 || w == 0.0f) return;
    atomicAdd(&dst[static_cast<size_t>(tok) * dim + d], w * src[static_cast<size_t>(row_in) * dim + d]);
}

}  // namespace

void mix_gather_rows_f32(const float* d_src, const int32_t* d_idx, float* d_dst, int count, int dim, void* stream) {
    const int dim4 = dim >> 2;
    if (count <= 0 || dim4 <= 0 || !d_src || !d_idx || !d_dst) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_gather_rows_kernel,
        dim3(static_cast<unsigned>((dim4 + 255) / 256), static_cast<unsigned>(count)),
        dim3(256),
        0, s,
        d_src, d_idx, d_dst, dim4);
}

void mix_scatter_add_weighted_f32(
    const float* d_src,
    const int32_t* d_tok_idx,
    const float* d_weights,
    float* d_dst,
    int count,
    int dim,
    void* stream) {
    if (count <= 0 || dim <= 0 || !d_src || !d_tok_idx || !d_weights || !d_dst) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_scatter_add_weighted_kernel,
        dim3(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(count)),
        dim3(256),
        0, s,
        d_src, d_tok_idx, d_weights, d_dst, dim);
}

namespace {
__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    uint32_t u;
    __builtin_memcpy(&u, &h2, sizeof(uint32_t));
    return u;
}

template <int B, bool GROUP_BF16_SCALE>
__global__ void __launch_bounds__(32, 16)
mix_mad1_dequant_to_f16_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    uint16_t* __restrict__ w_f16,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kDqRows = 16;
    const int chunk_base = static_cast<int>(blockIdx.x) * kDqRows;
    const int blk_k = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;

    static_assert((kRunRows & (kRunRows - 1)) == 0 && kBlockK == 128, "kRunRows/kBlockK power-of-2");
    const int run_base = chunk_base & ~(kRunRows - 1);
    const int chunk_in_run = chunk_base & (kRunRows - 1);
    const int nkb = K >> 7;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;
    const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int m = kSpan - 1; m >= 1; --m) {
        const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
        const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
        const uint32_t c4 = unpack_4codes_prefill<B>(load_raw_word_prefill<B>(rp, lane), lane);
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
    }

    for (int r = 0; r < kDqRows; ++r) {
        const int row = chunk_base + r;
        const uint8_t* rp = codes + static_cast<size_t>(row) * row_bytes + blk_byte_off;
        const uint32_t c4 = unpack_4codes_prefill<B>(load_raw_word_prefill<B>(rp, lane), lane);

        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

        const float sc = GROUP_BF16_SCALE
            ? bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k])
            : f32_scale[row];

        uint2* out_ptr = reinterpret_cast<uint2*>(w_f16 + static_cast<size_t>(row) * K + blk_k * kBlockK);
        out_ptr[lane] = make_uint2(
            f32x2_to_f16x2(mad1_decode_q(s0, mad_a, mad_b) * sc, mad1_decode_q(s1, mad_a, mad_b) * sc),
            f32x2_to_f16x2(mad1_decode_q(s2, mad_a, mad_b) * sc, mad1_decode_q(s3, mad_a, mad_b) * sc));
    }
}

__global__ void __launch_bounds__(256, 4)
mix_f32_to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n) {
    if (n <= 0) return;
    const size_t n_u = static_cast<size_t>(n);
    const size_t idx = (static_cast<size_t>(blockIdx.x) * blockDim.x + static_cast<size_t>(threadIdx.x)) * 16u;
    if (idx >= n_u) return;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(in) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (aligned16 && idx + 15u < n_u) {
        const float4* in4 = reinterpret_cast<const float4*>(in + idx);
        uint4* out4 = reinterpret_cast<uint4*>(out + idx);
        const float4 v0 = in4[0];
        const float4 v1 = in4[1];
        const float4 v2 = in4[2];
        const float4 v3 = in4[3];
        out4[0] = make_uint4(
            f32x2_to_f16x2(v0.x, v0.y), f32x2_to_f16x2(v0.z, v0.w),
            f32x2_to_f16x2(v1.x, v1.y), f32x2_to_f16x2(v1.z, v1.w));
        out4[1] = make_uint4(
            f32x2_to_f16x2(v2.x, v2.y), f32x2_to_f16x2(v2.z, v2.w),
            f32x2_to_f16x2(v3.x, v3.y), f32x2_to_f16x2(v3.z, v3.w));
        return;
    }
    const size_t end = (idx + 16u < n_u) ? (idx + 16u) : n_u;
    for (size_t j = idx; j < end; ++j) {
        const __half h = __float2half_rn(in[j]);
        uint16_t u;
        __builtin_memcpy(&u, &h, sizeof(uint16_t));
        out[j] = u;
    }
}

// Native RDNA 3 (gfx1101) WMMA FP16 GEMM: Y[M, N] = X[M, K] * W[N, K]^T.
// Block tile: BM=64 (tokens), BN=64 (N), BK=32 (K); 4 Wave32s (128 threads), each wave computes 32x32 (2x2 WMMA tiles).
typedef _Float16 mix_h16 __attribute__((ext_vector_type(16)));
typedef float mix_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ mix_h16 mix_wmma_ld16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(mix_h16, ab);
}

__device__ __forceinline__ uint4 mix_wmma_load_u4_checked(
    const uint16_t* __restrict__ base, int row, int K, int k_off) {
    const uint16_t* p = base + static_cast<size_t>(row) * K;
    if (k_off + 8 <= K && ((reinterpret_cast<uintptr_t>(p + k_off) & 15u) == 0u)) {
        return *reinterpret_cast<const uint4*>(p + k_off);
    }
    uint16_t tmp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (k_off + i < K) tmp[i] = p[k_off + i];
    }
    uint4 out;
    __builtin_memcpy(&out, tmp, sizeof(uint4));
    return out;
}

__global__ void __launch_bounds__(128, 4)
mix_f16_wmma_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;  // 40 halfs = 80 bytes (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];
    static_assert(sizeof(sX) + sizeof(sW) <= 65536u, "WMMA tile LDS exceeds gfx1101 64 KiB/CU");

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int sub = lane & 15;      // 0..15
    const int half = lane >> 4;     // 0 or 1

    const int wm = wave_id >> 1;    // 0 or 1 (covers 32 rows of M)
    const int wn = wave_id & 1;     // 0 or 1 (covers 32 cols of N)

    mix_f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Loader mapping: 128 threads load 64x32 = 2048 halfs = 256 uint4s -> 2 uint4 loads/thread per matrix
    const int ld_col = (tid & 3) * 8;      // 0, 8, 16, 24
    const int ld_row0 = tid >> 2;          // 0..31
    const int ld_row1 = ld_row0 + 32;      // 32..63

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gm0 = m0 + ld_row0;
        const int gm1 = m0 + ld_row1;
        *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
            (gm0 < M) ? mix_wmma_load_u4_checked(X, gm0, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
            (gm1 < M) ? mix_wmma_load_u4_checked(X, gm1, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);

        const int gn0 = n0 + ld_row0;
        const int gn1 = n0 + ld_row1;
        *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
            (gn0 < N) ? mix_wmma_load_u4_checked(W, gn0, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
            (gn1 < N) ? mix_wmma_load_u4_checked(W, gn1, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);

        mix_lds_barrier();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 32 + sub][kk]);
            const mix_h16 b1 = mix_wmma_ld16(&sW[wn * 32 + 16 + sub][kk]);

            // Note: on gfx11 WMMA, c[2*v + half, sub] = sum_k a_lane[sub, k] * b_lane[col, k].
            // Wait: in v_wmma_f32_16x16x16_f16_w32(A, B, C), A's row = (2*v + half) and B's col = sub!
            // Specifically: lane l provides A[l & 15, 0..15] and B[l & 15, 0..15], and produces C[row = 2*v + (l>>4), col = l & 15].
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        }
#endif
        if (k0 + BK < K) mix_lds_barrier();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n0 + wn * 32 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// High-intensity 128x128x32 RDNA 3 WMMA FP16 GEMM (8 Wave32s = 256 threads, 2x4 WMMA tiles/wave, 20 KiB LDS)
__global__ void __launch_bounds__(256, 2)
mix_f16_wmma_gemm_128x128_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;  // 40 halfs = 80 bytes
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];
    static_assert(sizeof(sX) + sizeof(sW) <= 65536u, "WMMA tile LDS exceeds gfx1101 64 KiB/CU");

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;

    const int wm = wave_id >> 1;    // 0..3 (covers 32 rows of M)
    const int wn = wave_id & 1;     // 0..1 (covers 64 cols of N)

    mix_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // 256 threads load 128x32 = 4096 halfs = 512 uint4s -> 2 uint4 loads/thread per matrix
    const int ld_col = (tid & 3) * 8;      // 0, 8, 16, 24
    const int ld_row0 = tid >> 2;          // 0..63
    const int ld_row1 = ld_row0 + 64;      // 64..127

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gm0 = m0 + ld_row0;
        const int gm1 = m0 + ld_row1;
        *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
            (gm0 < M) ? mix_wmma_load_u4_checked(X, gm0, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
            (gm1 < M) ? mix_wmma_load_u4_checked(X, gm1, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);

        const int gn0 = n0 + ld_row0;
        const int gn1 = n0 + ld_row1;
        *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
            (gn0 < N) ? mix_wmma_load_u4_checked(W, gn0, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
            (gn1 < N) ? mix_wmma_load_u4_checked(W, gn1, K, k0 + ld_col) : make_uint4(0, 0, 0, 0);

        mix_lds_barrier();

        mix_wmma_accum_2x4<STRIDE, BK>(sX, sW, acc, wm, wn, sub);
        if (k0 + BK < K) mix_lds_barrier();
    }

    mix_wmma_store_2x4(Y, acc, M, N, m0, n0, wm, wn, sub, half);
}

// Software-pipelined 128x128x32 RDNA 3 WMMA FP16 GEMM (Wave 9B, STRATA_MIX_PF_WMMA_V2=1):
// Prefetches next K-tile into registers BEFORE the 16 WMMA ops to overlap VRAM/L2 latency with compute
// while preserving 20 KiB LDS (2 WG/CU occupancy) and bit-exact FP16 WMMA outputs.
static inline bool env_mix_pf_hipblaslt_f16() {
    const char* v = std::getenv("STRATA_MIX_PF_HIPBLASLT_F16");
    return !(v && v[0] == '0' && v[1] == '\0');
}

// Default OFF: live timing autotune across 16 hipBLASLt heuristic algorithms selects
// different Tensile kernels (with different reduction order) across runs, breaking
// long-context determinism (32K self-comparison KLD = 0.044). Keep opt-in (=1).
static inline bool env_mix_pf_hipblaslt_autotune() {
    const char* v = std::getenv("STRATA_MIX_PF_HIPBLASLT_AUTOTUNE");
    return v && v[0] == '1' && v[1] == '\0';
}

__global__ void __launch_bounds__(256)
mix_f16_to_f32_from_tail_kernel(const uint16_t* __restrict__ src_f16, float* __restrict__ dst_f32, size_t n) {
    const size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(src_f16) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(dst_f32) & 15u) == 0u);
    if (aligned16 && i + 7 < n) {
        const uint4 v = *reinterpret_cast<const uint4*>(src_f16 + i);
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
        *reinterpret_cast<float4*>(dst_f32 + i) = make_float4(f0.x, f0.y, f1.x, f1.y);
        *reinterpret_cast<float4*>(dst_f32 + i + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (size_t j = i; j < n && j < i + 8; ++j) {
            dst_f32[j] = __half2float(*reinterpret_cast<const __half*>(src_f16 + j));
        }
    }
}

static bool try_hipblaslt_f16_gemm_to_f32(
    const uint16_t* d_x_f16,
    const uint16_t* d_w_f16,
    float* d_y_f32,
    int M, int N, int K,
    hipStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0 || !d_x_f16 || !d_w_f16 || !d_y_f32) return false;
    if (static_cast<size_t>(N) > (SIZE_MAX / sizeof(uint16_t)) / static_cast<size_t>(M)) return false;

    struct ShapeKey {
        int M;
        int N;
        int K;
        bool operator==(const ShapeKey& o) const noexcept {
            return M == o.M && N == o.N && K == o.K;
        }
    };
    struct ShapeKeyHash {
        size_t operator()(const ShapeKey& k) const noexcept {
            size_t h = static_cast<size_t>(k.M);
            h ^= static_cast<size_t>(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            h ^= static_cast<size_t>(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
            return h;
        }
    };
    struct LtState {
        hipblasLtHandle_t handle = nullptr;
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        void* ws = nullptr;
        size_t ws_bytes = 32u * 1024u * 1024u;
        uint16_t* tmp_f16 = nullptr;
        size_t tmp_elems = 0;
        hipStream_t last_stream = nullptr;
        hipEvent_t last_evt = nullptr;
        bool has_last_evt = false;
        bool ok = false;
        struct CachedPlan {
            hipblasLtMatrixLayout_t layA = nullptr;
            hipblasLtMatrixLayout_t layB = nullptr;
            hipblasLtMatrixLayout_t layC = nullptr;
            hipblasLtMatmulAlgo_t algo{};
            int cached_m = 0;
            bool valid = false;
            void destroy_layouts() noexcept {
                if (layA) { (void)hipblasLtMatrixLayoutDestroy(layA); layA = nullptr; }
                if (layB) { (void)hipblasLtMatrixLayoutDestroy(layB); layB = nullptr; }
                if (layC) { (void)hipblasLtMatrixLayoutDestroy(layC); layC = nullptr; }
            }
        };
        std::unordered_map<ShapeKey, CachedPlan, ShapeKeyHash> cache;
        struct LruPlan : CachedPlan {
            strata::core::HipblasLtSecondaryLayouts<hipblasLtMatrixLayout_t> secondary;
            static void destroy(hipblasLtMatrixLayout_t layout) noexcept {
                (void)hipblasLtMatrixLayoutDestroy(layout);
            }
            void destroy_layouts() noexcept {
                secondary.clear(destroy);
                CachedPlan::destroy_layouts();
            }
        };
        // Only updated under st_mu. Avoid a second LRU lock on unchanged capacity.
        size_t applied_capacity = strata::core::kHipblasLtAlgoCacheDefaultCap;
        strata::core::HipblasLtAlgoCache<LruPlan> lru_cache{applied_capacity};
        LtState() {
            if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
                handle = nullptr;
                return;
            }
            if (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) {
                desc = nullptr;
                (void)hipblasLtDestroy(handle);
                handle = nullptr;
                return;
            }
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            (void)hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS) {
                pref = nullptr;
                (void)hipblasLtMatmulDescDestroy(desc);
                desc = nullptr;
                (void)hipblasLtDestroy(handle);
                handle = nullptr;
                return;
            }
            if (hipMalloc(&ws, ws_bytes) != hipSuccess) {
                (void)hipGetLastError();
                ws = nullptr;
                ws_bytes = 0;
            }
            (void)hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            if (hipEventCreateWithFlags(&last_evt, hipEventDisableTiming) != hipSuccess) {
                (void)hipGetLastError();
                last_evt = nullptr;
            }
            ok = true;
        }
        ~LtState() {
            if (has_last_evt && last_evt) { (void)hipEventSynchronize(last_evt); }
            lru_cache.clear([](const strata::core::HipblasLtShapeKey&, LruPlan& p) {
                p.destroy_layouts();
            });
            for (auto& kv : cache) {
                kv.second.destroy_layouts();
            }
            cache.clear();
            if (last_evt) { (void)hipEventDestroy(last_evt); last_evt = nullptr; }
            if (pref) { (void)hipblasLtMatmulPreferenceDestroy(pref); pref = nullptr; }
            if (desc) { (void)hipblasLtMatmulDescDestroy(desc); desc = nullptr; }
            if (handle) { (void)hipblasLtDestroy(handle); handle = nullptr; }
            if (ws) { (void)hipFree(ws); ws = nullptr; }
            if (tmp_f16) { (void)hipFree(tmp_f16); tmp_f16 = nullptr; }
        }
    };
    static std::mutex st_mu;
    std::lock_guard<std::mutex> lock(st_mu);
    static LtState st;
    if (!st.ok) return false;

    hipStreamCaptureStatus cap_status = hipStreamCaptureStatusNone;
    const bool capturing =
        (hipStreamIsCapturing(s, &cap_status) == hipSuccess) &&
        (cap_status != hipStreamCaptureStatusNone);

    if (st.has_last_evt && st.last_evt && st.last_stream != s) {
        if (capturing) return false;
        (void)hipStreamWaitEvent(s, st.last_evt, 0);
    }

    const size_t mn = static_cast<size_t>(M) * static_cast<size_t>(N);
    if (mn > st.tmp_elems) {
        if (capturing) return false;
        if (st.tmp_f16) {
            if (st.has_last_evt && st.last_evt) {
                (void)hipEventSynchronize(st.last_evt);
            }
            (void)hipStreamSynchronize(s);
            (void)hipFree(st.tmp_f16);
        }
        st.tmp_f16 = nullptr;
        st.tmp_elems = 0;
        if (hipMalloc(&st.tmp_f16, mn * sizeof(uint16_t)) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        st.tmp_elems = mn;
    }

    auto build_plan = [&](LtState::CachedPlan& plan) -> bool {
        if (hipblasLtMatrixLayoutCreate(&plan.layA, HIP_R_16F, K, N, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&plan.layB, HIP_R_16F, K, M, K) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatrixLayoutCreate(&plan.layC, HIP_R_16F, N, M, N) != HIPBLAS_STATUS_SUCCESS) {
            plan.destroy_layouts();
            return false;
        }
        constexpr int kMaxHeur = 16;
        hipblasLtMatmulHeuristicResult_t heur[kMaxHeur];
        int returned = 0;
        if (hipblasLtMatmulAlgoGetHeuristic(
                st.handle, st.desc, plan.layA, plan.layB, plan.layC, plan.layC,
                st.pref, kMaxHeur, heur, &returned) != HIPBLAS_STATUS_SUCCESS || returned <= 0) {
            plan.destroy_layouts();
            return false;
        }
        int best_idx = 0;
        if (returned > 1 && env_mix_pf_hipblaslt_autotune() && !capturing) {
            hipEvent_t ev0 = nullptr, ev1 = nullptr;
            bool tune_ran = false;
            int found_idx = -1;
            if (hipEventCreate(&ev0) == hipSuccess && hipEventCreate(&ev1) == hipSuccess) {
                tune_ran = true;
                const float t_alpha = 1.0f, t_beta = 0.0f;
                float best_ms = 1e30f;
                for (int idx = 0; idx < returned; ++idx) {
                    if (hipblasLtMatmul(
                            st.handle, st.desc, &t_alpha,
                            d_w_f16, plan.layA, d_x_f16, plan.layB,
                            &t_beta, st.tmp_f16, plan.layC, st.tmp_f16, plan.layC,
                            &heur[idx].algo, st.ws, st.ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    if (hipEventRecord(ev0, s) != hipSuccess) break;
                    bool run_ok = true;
                    for (int it = 0; it < 2; ++it) {
                        if (hipblasLtMatmul(
                                st.handle, st.desc, &t_alpha,
                                d_w_f16, plan.layA, d_x_f16, plan.layB,
                                &t_beta, st.tmp_f16, plan.layC, st.tmp_f16, plan.layC,
                                &heur[idx].algo, st.ws, st.ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) {
                            run_ok = false;
                            break;
                        }
                    }
                    if (!run_ok) continue;
                    if (hipEventRecord(ev1, s) != hipSuccess || hipEventSynchronize(ev1) != hipSuccess) break;
                    float ms = 0.0f;
                    if (hipEventElapsedTime(&ms, ev0, ev1) == hipSuccess && ms > 0.0f && ms < best_ms) {
                        best_ms = ms;
                        found_idx = idx;
                    }
                }
            }
            if (ev0) (void)hipEventDestroy(ev0);
            if (ev1) (void)hipEventDestroy(ev1);
            if (tune_ran && found_idx < 0) {
                plan.destroy_layouts();
                return false;
            }
            if (found_idx >= 0) best_idx = found_idx;
        }
        plan.algo = heur[best_idx].algo;
        plan.cached_m = M;
        plan.valid = true;
        return true;
    };

    const float alpha = 1.0f, beta = 0.0f;

    // Quantization-agnostic & model-agnostic bounded LRU shape-keyed cache
    // (M_bucket, N, K, dtype, transA, transB), guarded by dynamic STRATA_HIPBLASLT_ALGO_CACHE (default OFF).
    if (strata::core::hipblaslt_algo_cache_enabled()) {
        // All victims share the same last-use event until this call records
        // the next one under st_mu. Only coalesce successful waits.
        bool last_event_synced = false;
        auto evict_plan = [&](const strata::core::HipblasLtShapeKey&, LtState::LruPlan& p) {
            if (!capturing && st.has_last_evt && st.last_evt && !last_event_synced) {
                last_event_synced = hipEventSynchronize(st.last_evt) == hipSuccess;
            }
            p.destroy_layouts();
        };
        if (!capturing) {
            const size_t capacity = strata::core::hipblaslt_algo_cache_capacity();
            if (capacity != st.applied_capacity) {
                st.lru_cache.set_capacity(capacity, evict_plan);
                st.applied_capacity = capacity;
            }
        }
        const strata::core::HipblasLtShapeKey lru_key = strata::core::make_hipblaslt_shape_key(
            M, N, K,
            strata::core::HipblasLtDtype::FP16,
            strata::core::HipblasLtTranspose::OpT,
            strata::core::HipblasLtTranspose::OpN);

        bool matmul_ok = false;
        bool exact_m_hit = false;
        const bool hit = st.lru_cache.with_hit(lru_key, [&](LtState::LruPlan& plan) {
            if (!plan.valid || !plan.layA) return;
            if (plan.cached_m == M && plan.layB && plan.layC) {
                exact_m_hit = true;
                matmul_ok = (hipblasLtMatmul(
                    st.handle, st.desc, &alpha,
                    d_w_f16, plan.layA, d_x_f16, plan.layB,
                    &beta, st.tmp_f16, plan.layC, st.tmp_f16, plan.layC,
                    &plan.algo, st.ws, st.ws_bytes, s) == HIPBLAS_STATUS_SUCCESS);
            } else {
                // Share layA and the bucket algorithm. Keep one additional
                // successful B/C pair for recurring tails without re-tuning.
                matmul_ok = plan.secondary.run(M, capturing,
                    [&](hipblasLtMatrixLayout_t& b, hipblasLtMatrixLayout_t& c) {
                        return hipblasLtMatrixLayoutCreate(&b, HIP_R_16F, K, M, K) == HIPBLAS_STATUS_SUCCESS &&
                               hipblasLtMatrixLayoutCreate(&c, HIP_R_16F, N, M, N) == HIPBLAS_STATUS_SUCCESS;
                    },
                    [&](hipblasLtMatrixLayout_t b, hipblasLtMatrixLayout_t c) {
                        return hipblasLtMatmul(
                            st.handle, st.desc, &alpha,
                            d_w_f16, plan.layA, d_x_f16, b,
                            &beta, st.tmp_f16, c, st.tmp_f16, c,
                            &plan.algo, st.ws, st.ws_bytes, s) == HIPBLAS_STATUS_SUCCESS;
                    }, LtState::LruPlan::destroy);
            }
        });
        bool need_fresh = !hit;
        if (hit && !matmul_ok) {
            (void)hipGetLastError();
            if (exact_m_hit) {
                if (!capturing) {
                    (void)st.lru_cache.erase(lru_key, evict_plan);
                }
                return false;
            }
            // Bucket-hit algo was incompatible with this exact M: build an exact-M plan.
            need_fresh = true;
        }
        if (need_fresh) {
            if (capturing) return false;
            LtState::LruPlan fresh{};
            if (!build_plan(fresh)) {
                (void)hipGetLastError();
                return false;
            }
            if (hipblasLtMatmul(
                    st.handle, st.desc, &alpha,
                    d_w_f16, fresh.layA, d_x_f16, fresh.layB,
                    &beta, st.tmp_f16, fresh.layC, st.tmp_f16, fresh.layC,
                    &fresh.algo, st.ws, st.ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) {
                fresh.destroy_layouts();
                (void)hipGetLastError();
                return false;
            }
            st.lru_cache.put(lru_key, fresh, evict_plan);
        }
    } else {
        const ShapeKey key{M, N, K};
        auto it = st.cache.find(key);
        if (it == st.cache.end() || !it->second.valid) {
            if (capturing) return false;
            LtState::CachedPlan fresh{};
            if (!build_plan(fresh)) {
                if (it != st.cache.end()) {
                    it->second.destroy_layouts();
                    st.cache.erase(it);
                }
                (void)hipGetLastError();
                return false;
            }
            if (it != st.cache.end()) {
                if (st.has_last_evt && st.last_evt) {
                    (void)hipEventSynchronize(st.last_evt);
                }
                it->second.destroy_layouts();
                it->second = fresh;
            } else {
                if (st.cache.size() >= strata::core::kHipblasLtAlgoCacheDefaultCap) {
                    if (st.has_last_evt && st.last_evt) {
                        (void)hipEventSynchronize(st.last_evt);
                    }
                    for (auto& kv : st.cache) {
                        kv.second.destroy_layouts();
                    }
                    st.cache.clear();
                }
                it = st.cache.emplace(key, fresh).first;
            }
        }
        auto& plan = it->second;
        if (hipblasLtMatmul(st.handle, st.desc, &alpha,
                            d_w_f16, plan.layA, d_x_f16, plan.layB,
                            &beta, st.tmp_f16, plan.layC, st.tmp_f16, plan.layC,
                            &plan.algo, st.ws, st.ws_bytes, s) != HIPBLAS_STATUS_SUCCESS) {
            plan.valid = false;
            plan.destroy_layouts();
            st.cache.erase(it);
            (void)hipGetLastError();
            return false;
        }
    }

    const unsigned blocks = static_cast<unsigned>((mn + 2047u) / 2048u);
    hipLaunchKernelGGL(mix_f16_to_f32_from_tail_kernel, dim3(blocks), dim3(256), 0, s, st.tmp_f16, d_y_f32, mn);
    if (!capturing && st.last_evt && hipEventRecord(st.last_evt, s) == hipSuccess) {
        st.last_stream = s;
        st.has_last_evt = true;
    }
    return true;
}

static inline bool env_mix_pf_wmma_v3() {
    const char* v = std::getenv("STRATA_MIX_PF_WMMA_V3");
    return !(v && v[0] == '0' && v[1] == '\0');
}

__device__ __forceinline__ void mix_wmma_swizzle_2d(int& pid_m, int& pid_n) {
    const uint32_t tiles_n = static_cast<uint32_t>(gridDim.x);
    const uint32_t tiles_m = static_cast<uint32_t>(gridDim.y);
    const uint32_t pid = static_cast<uint32_t>(blockIdx.y) * tiles_n + static_cast<uint32_t>(blockIdx.x);
    const auto coord = strata::gfx1101::ext_wave5::map_block_to_tile_grouped(
        pid, tiles_m, tiles_n, 1u, 1u, strata::gfx1101::ext_wave5::kDefaultWGMNavi32);
    pid_m = static_cast<int>(coord.row);
    pid_n = static_cast<int>(coord.col);
}

__device__ __forceinline__ int mix_wmma_b128_swizzle_col(int row, int col) {
    return col ^ (((row >> 1) & 3) << 3);  // 16B-aligned in [0, 31], 2-way bank-conflict bound @ BK=32
}

__device__ __forceinline__ mix_h16 mix_wmma_ld16_swizzled(const uint16_t* row_ptr, int row, int kk) {
    const uint4 a = *reinterpret_cast<const uint4*>(row_ptr + mix_wmma_b128_swizzle_col(row, kk));
    const uint4 b = *reinterpret_cast<const uint4*>(row_ptr + mix_wmma_b128_swizzle_col(row, kk + 8));
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(mix_h16, ab);
}

template <int STRIDE, int BK, bool SWIZZLE_B128 = false>
__device__ __forceinline__ void mix_wmma_accum_2x4(
    const uint16_t (&sX)[128][STRIDE],
    const uint16_t (&sW)[128][STRIDE],
    mix_f8 (&acc)[2][4],
    int wm, int wn, int sub) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
        const int rx0 = wm * 32 + sub;
        const int rx1 = rx0 + 16;
        const int rw0 = wn * 64 + sub;
        const mix_h16 a0 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sX[rx0], rx0, kk) : mix_wmma_ld16(&sX[rx0][kk]);
        const mix_h16 a1 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sX[rx1], rx1, kk) : mix_wmma_ld16(&sX[rx1][kk]);
        const mix_h16 b0 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sW[rw0], rw0, kk) : mix_wmma_ld16(&sW[rw0][kk]);
        const mix_h16 b1 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sW[rw0 + 16], rw0 + 16, kk) : mix_wmma_ld16(&sW[rw0 + 16][kk]);
        const mix_h16 b2 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sW[rw0 + 32], rw0 + 32, kk) : mix_wmma_ld16(&sW[rw0 + 32][kk]);
        const mix_h16 b3 = SWIZZLE_B128 ? mix_wmma_ld16_swizzled(sW[rw0 + 48], rw0 + 48, kk) : mix_wmma_ld16(&sW[rw0 + 48][kk]);

        acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
        acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
        acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
        acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
        acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
        acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
        acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
    }
#else
    (void)sX; (void)sW; (void)acc; (void)wm; (void)wn; (void)sub;
#endif
}

__device__ __forceinline__ void mix_wmma_store_2x4(
    float* __restrict__ Y,
    const mix_f8 (&acc)[2][4],
    int M, int N, int m0, int n0, int wm, int wn, int sub, int half) {
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 64 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// Wave 12: Double-buffered LDS 128x128 WMMA GEMM (STRATA_MIX_PF_WMMA_V3, default ON, =0 opt-out).
// Cuts __syncthreads() in half (1 barrier per BK=32 tile) using 32 KiB XOR-swizzled ping-pong LDS (2 WGs/CU on gfx1101).
__global__ void __launch_bounds__(256, 2)
mix_f16_wmma_gemm_128x128_v3_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, BK = 32;
    constexpr int STRIDE = BK;
    __shared__ __align__(16) uint16_t sX[2][BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[2][BN][STRIDE];
    static_assert(
        strata::gfx1101::ext_wave5::align_lds_tensile_gfx11(sizeof(sX) + sizeof(sW)) <= 32768u,
        "WMMA v3 ping-pong LDS must fit 2 WGs/CU in gfx1101 64 KiB/WG");

    int pid_m, pid_n;
    mix_wmma_swizzle_2d(pid_m, pid_n);

    const int m0 = pid_m * BM;
    const int n0 = pid_n * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = wave_id >> 1;
    const int wn = wave_id & 1;

    mix_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const int ld_col = (tid & 3) * 8;
    const int ld_row0 = tid >> 2;
    const int ld_row1 = ld_row0 + 64;
    const int gm0 = m0 + ld_row0;
    const int gm1 = m0 + ld_row1;
    const int gn0 = n0 + ld_row0;
    const int gn1 = n0 + ld_row1;
    const bool vm0 = (gm0 < M);
    const bool vm1 = (gm1 < M);
    const bool vn0 = (gn0 < N);
    const bool vn1 = (gn1 < N);

    const int sw_col = mix_wmma_b128_swizzle_col(ld_row0, ld_col);
    const bool fast_k =
        ((K & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) == 0u);
    const size_t k_stride = static_cast<size_t>(K);

    int buf = 0;
    *reinterpret_cast<uint4*>(&sX[0][ld_row0][sw_col]) =
        vm0 ? mix_wmma_load_u4_checked(X, gm0, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sX[0][ld_row1][sw_col]) =
        vm1 ? mix_wmma_load_u4_checked(X, gm1, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[0][ld_row0][sw_col]) =
        vn0 ? mix_wmma_load_u4_checked(W, gn0, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[0][ld_row1][sw_col]) =
        vn1 ? mix_wmma_load_u4_checked(W, gn1, K, ld_col) : make_uint4(0, 0, 0, 0);
    mix_lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        const int nbuf = buf ^ 1;
        uint4 nx0 = make_uint4(0, 0, 0, 0), nx1 = make_uint4(0, 0, 0, 0);
        uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
        if (kn < K) {
            if (fast_k && kn + BK <= K) {
                if (vm0) nx0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * k_stride + kn + ld_col);
                if (vm1) nx1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * k_stride + kn + ld_col);
                if (vn0) nw0 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * k_stride + kn + ld_col);
                if (vn1) nw1 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * k_stride + kn + ld_col);
            } else {
                if (vm0) nx0 = mix_wmma_load_u4_checked(X, gm0, K, kn + ld_col);
                if (vm1) nx1 = mix_wmma_load_u4_checked(X, gm1, K, kn + ld_col);
                if (vn0) nw0 = mix_wmma_load_u4_checked(W, gn0, K, kn + ld_col);
                if (vn1) nw1 = mix_wmma_load_u4_checked(W, gn1, K, kn + ld_col);
            }
        }

        mix_wmma_accum_2x4<STRIDE, BK, true>(sX[buf], sW[buf], acc, wm, wn, sub);
        if (kn < K) {
            *reinterpret_cast<uint4*>(&sX[nbuf][ld_row0][sw_col]) = nx0;
            *reinterpret_cast<uint4*>(&sX[nbuf][ld_row1][sw_col]) = nx1;
            *reinterpret_cast<uint4*>(&sW[nbuf][ld_row0][sw_col]) = nw0;
            *reinterpret_cast<uint4*>(&sW[nbuf][ld_row1][sw_col]) = nw1;
            mix_lds_barrier();
            buf = nbuf;
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 64 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = m0 + wm * 32 + mi * 16 + r * 2 + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][r];
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 2)
mix_f16_wmma_gemm_128x128_v2_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];
    static_assert(sizeof(sX) + sizeof(sW) <= 65536u, "WMMA tile LDS exceeds gfx1101 64 KiB/CU");

    // L2-aware 2D tile swizzle (GROUP_M = 8): keeps W's 128xK strip hot in gfx1101's 4 MiB L2 across 8 M-tiles
    int pid_m, pid_n;
    mix_wmma_swizzle_2d(pid_m, pid_n);

    const int m0 = pid_m * BM;
    const int n0 = pid_n * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = wave_id >> 1;
    const int wn = wave_id & 1;

    mix_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const int ld_col = (tid & 3) * 8;
    const int ld_row0 = tid >> 2;
    const int ld_row1 = ld_row0 + 64;
    const int gm0 = m0 + ld_row0;
    const int gm1 = m0 + ld_row1;
    const int gn0 = n0 + ld_row0;
    const int gn1 = n0 + ld_row1;
    const bool vm0 = (gm0 < M);
    const bool vm1 = (gm1 < M);
    const bool vn0 = (gn0 < N);
    const bool vn1 = (gn1 < N);

    // Prologue: load tile k0 = 0 into LDS
    *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
        vm0 ? mix_wmma_load_u4_checked(X, gm0, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
        vm1 ? mix_wmma_load_u4_checked(X, gm1, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
        vn0 ? mix_wmma_load_u4_checked(W, gn0, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
        vn1 ? mix_wmma_load_u4_checked(W, gn1, K, ld_col) : make_uint4(0, 0, 0, 0);
    mix_lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        uint4 nx0 = make_uint4(0, 0, 0, 0), nx1 = make_uint4(0, 0, 0, 0);
        uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
        if (kn < K) {
            if (vm0) nx0 = mix_wmma_load_u4_checked(X, gm0, K, kn + ld_col);
            if (vm1) nx1 = mix_wmma_load_u4_checked(X, gm1, K, kn + ld_col);
            if (vn0) nw0 = mix_wmma_load_u4_checked(W, gn0, K, kn + ld_col);
            if (vn1) nw1 = mix_wmma_load_u4_checked(W, gn1, K, kn + ld_col);
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 64 + sub][kk]);
            const mix_h16 b1 = mix_wmma_ld16(&sW[wn * 64 + 16 + sub][kk]);
            const mix_h16 b2 = mix_wmma_ld16(&sW[wn * 64 + 32 + sub][kk]);
            const mix_h16 b3 = mix_wmma_ld16(&sW[wn * 64 + 48 + sub][kk]);

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
        }
#endif
        if (kn < K) {
            mix_lds_barrier();
            *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) = nx0;
            *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) = nx1;
            *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) = nw0;
            *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) = nw1;
            mix_lds_barrier();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 64 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// JartX/vllm WMMA v4 64x32 tile (128 threads = 4 Wave32s, 7.5 KiB LDS = up to 4-5 WG/CU, register-prefetched next K-tile).
// Eliminates 60-CU underfill & Tail Effect on small-N / small-M dense prefill shapes (hc_down, router, sh_gate/up, attn.k/v, 192K M=256).
__global__ void __launch_bounds__(128, 6)
mix_f16_wmma_gemm_64x32_v2_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64, BN = 32, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];
    static_assert(sizeof(sX) + sizeof(sW) <= 65536u, "WMMA tile LDS exceeds gfx1101 64 KiB/CU");

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = wave_id >> 1;  // 0..1 (32 rows/wave)
    const int wn = wave_id & 1;   // 0..1 (16 cols/wave)

    mix_f8 acc[2];
    acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int ld_col = (tid & 3) * 8;
    const int ld_row0 = tid >> 2;       // 0..31
    const int ld_row1 = ld_row0 + 32;   // 32..63
    const int gm0 = m0 + ld_row0;
    const int gm1 = m0 + ld_row1;
    const int gn0 = n0 + ld_row0;
    const bool vm0 = (gm0 < M);
    const bool vm1 = (gm1 < M);
    const bool vn0 = (gn0 < N);

    *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
        vm0 ? mix_wmma_load_u4_checked(X, gm0, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
        vm1 ? mix_wmma_load_u4_checked(X, gm1, K, ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
        vn0 ? mix_wmma_load_u4_checked(W, gn0, K, ld_col) : make_uint4(0, 0, 0, 0);
    mix_lds_barrier();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        uint4 nx0 = make_uint4(0, 0, 0, 0), nx1 = make_uint4(0, 0, 0, 0);
        uint4 nw0 = make_uint4(0, 0, 0, 0);
        if (kn < K) {
            if (vm0) nx0 = mix_wmma_load_u4_checked(X, gm0, K, kn + ld_col);
            if (vm1) nx1 = mix_wmma_load_u4_checked(X, gm1, K, kn + ld_col);
            if (vn0) nw0 = mix_wmma_load_u4_checked(W, gn0, K, kn + ld_col);
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 16 + sub][kk]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1]);
        }
#endif
        if (kn < K) {
            mix_lds_barrier();
            *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) = nx0;
            *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) = nx1;
            *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) = nw0;
            mix_lds_barrier();
        }
    }

    const int col = n0 + wn * 16 + sub;
    if (col < N) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                if (row < M) {
                    Y[static_cast<size_t>(row) * N + col] = acc[mi][v];
                }
            }
        }
    }
}

__device__ __forceinline__ float mix_block256_sum_dpp(float v, float (&sh)[8], int warp, int lane) {
    v = wave32_sum_dpp(v);
    if (lane == 0) sh[warp] = v;
    mix_lds_barrier();
    if (warp == 0) {
        float ws = (lane < 8) ? sh[lane] : 0.0f;
        ws = wave32_sum_dpp(ws);
        if (lane == 0) sh[0] = ws;
    }
    mix_lds_barrier();
    return sh[0];
}

__global__ void __launch_bounds__(256, 4)
mix_hc_norm_f32_f16_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    int hc,
    int D,
    float eps,
    float* __restrict__ hn_f32,
    uint16_t* __restrict__ hn_f16) {
    __shared__ __align__(16) float sh[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const float* hp = h + base;
    const float* wp = w + static_cast<size_t>(blockIdx.y) * D;
    float* hnp = hn_f32 + base;
    uint16_t* h16p = hn_f16 + base;
    const bool vec_aligned =
        (((reinterpret_cast<uintptr_t>(hp) | reinterpret_cast<uintptr_t>(wp) |
           reinterpret_cast<uintptr_t>(hnp)) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(h16p) & 7u) == 0u);
    const float4* h4 = reinterpret_cast<const float4*>(hp);
    const float4* w4 = reinterpret_cast<const float4*>(wp);
    float4* hn4 = reinterpret_cast<float4*>(hnp);
    uint2* h16_4 = reinterpret_cast<uint2*>(h16p);

    if (vec_aligned && D == 2048) {
        const float4 v0 = h4[tid];
        const float4 v1 = h4[tid + 256];
        float ss = v0.x * v0.x;
        ss = fmaf(v0.y, v0.y, ss);
        ss = fmaf(v0.z, v0.z, ss);
        ss = fmaf(v0.w, v0.w, ss);
        ss = fmaf(v1.x, v1.x, ss);
        ss = fmaf(v1.y, v1.y, ss);
        ss = fmaf(v1.z, v1.z, ss);
        ss = fmaf(v1.w, v1.w, ss);
        const float sum_sq = mix_block256_sum_dpp(ss, sh, warp, lane);
        const float r = rsqrtf(fmaf(sum_sq, 1.0f / 2048.0f, eps));
        const float4 w0 = w4[tid];
        const float4 w1 = w4[tid + 256];
        const float4 o0 = make_float4(v0.x * r * (1.0f + w0.x), v0.y * r * (1.0f + w0.y),
                                      v0.z * r * (1.0f + w0.z), v0.w * r * (1.0f + w0.w));
        const float4 o1 = make_float4(v1.x * r * (1.0f + w1.x), v1.y * r * (1.0f + w1.y),
                                      v1.z * r * (1.0f + w1.z), v1.w * r * (1.0f + w1.w));
        hn4[tid] = o0;
        hn4[tid + 256] = o1;
        h16_4[tid] = make_uint2(f32x2_to_f16x2(o0.x, o0.y), f32x2_to_f16x2(o0.z, o0.w));
        h16_4[tid + 256] = make_uint2(f32x2_to_f16x2(o1.x, o1.y), f32x2_to_f16x2(o1.z, o1.w));
        return;
    }

    const int d4 = vec_aligned ? (D >> 2) : 0;
    const int tail_start = d4 << 2;
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 v = h4[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
    for (int i = tail_start + tid; i < D; i += 256) {
        const float v = hp[i];
        ss = fmaf(v, v, ss);
    }
    const float sum_sq = mix_block256_sum_dpp(ss, sh, warp, lane);
    const float r = rsqrtf(sum_sq / static_cast<float>(D) + eps);
    for (int i = tid; i < d4; i += 256) {
        const float4 v = h4[i];
        const float4 wv = w4[i];
        const float4 o = make_float4(v.x * r * (1.0f + wv.x), v.y * r * (1.0f + wv.y),
                                     v.z * r * (1.0f + wv.z), v.w * r * (1.0f + wv.w));
        hn4[i] = o;
        h16_4[i] = make_uint2(f32x2_to_f16x2(o.x, o.y), f32x2_to_f16x2(o.z, o.w));
    }
    for (int i = tail_start + tid; i < D; i += 256) {
        const float o = hp[i] * r * (1.0f + wp[i]);
        hnp[i] = o;
        const __half oh = __float2half_rn(o);
        uint16_t u;
        __builtin_memcpy(&u, &oh, sizeof(uint16_t));
        h16p[i] = u;
    }
}

__global__ void __launch_bounds__(256, 4)
mix_hc_down_act_f16_kernel(
    const float* __restrict__ t,
    uint16_t* __restrict__ t_f16,
    int total4,
    float inv_hc) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    const float4 v = reinterpret_cast<const float4*>(t)[i];
    const float x0 = v.x * inv_hc; const float y0 = x0 / (1.0f + __expf(-x0));
    const float x1 = v.y * inv_hc; const float y1 = x1 / (1.0f + __expf(-x1));
    const float x2 = v.z * inv_hc; const float y2 = x2 / (1.0f + __expf(-x2));
    const float x3 = v.w * inv_hc; const float y3 = x3 / (1.0f + __expf(-x3));
    reinterpret_cast<uint2*>(t_f16)[i] = make_uint2(f32x2_to_f16x2(y0, y1), f32x2_to_f16x2(y2, y3));
}

// Zero-atomic token-centric prefill MoE combine + shared MLP + HC inject (float4 vectorized, 0 spills, exact parity).
__global__ void __launch_bounds__(256, 4)
mix_pf_moe_combine_hc_inject_kernel(
    float* __restrict__ h,
    const float* __restrict__ dn_out,
    const int32_t* __restrict__ tok_slots,
    const float* __restrict__ rw,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int n,
    int top_k,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int D4 = D >> 2;
    const int tok = static_cast<int>(blockIdx.y);
    if (d4 >= D4 || tok >= n) return;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    const int base_k = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int slot = tok_slots[base_k + k];
        const float w = rw[base_k + k];
        if (slot < 0 || w == 0.0f) continue;
        const float4 v = reinterpret_cast<const float4*>(dn_out + static_cast<size_t>(slot) * D)[d4];
        sx = fmaf(w, v.x, sx);
        sy = fmaf(w, v.y, sy);
        sz = fmaf(w, v.z, sz);
        sw = fmaf(w, v.w, sw);
    }
    const float g = 1.0f / (1.0f + __expf(-sg[tok]));
    const float4 sh = reinterpret_cast<const float4*>(shared + static_cast<size_t>(tok) * D)[d4];
    sx = fmaf(g, sh.x, sx);
    sy = fmaf(g, sh.y, sy);
    sz = fmaf(g, sh.z, sz);
    sw = fmaf(g, sh.w, sw);

    const float* raw_t = raw + static_cast<size_t>(tok) * hc;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float rc = raw_t[c];
        const float sc = 2.0f / (1.0f + __expf(-rc * inv_hc));
        float4* h4 = reinterpret_cast<float4*>(h + (static_cast<size_t>(tok) * hc + c) * D) + d4;
        float4 hv = *h4;
        hv.x = fmaf(sc, sx, hv.x);
        hv.y = fmaf(sc, sy, hv.y);
        hv.z = fmaf(sc, sz, hv.z);
        hv.w = fmaf(sc, sw, hv.w);
        *h4 = hv;
    }
}

__global__ void __launch_bounds__(256, 4)
mix_bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int n4) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 b = reinterpret_cast<const uint2*>(in)[i];
    const float f0 = bf16_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu));
    const float f1 = bf16_to_f32(static_cast<uint16_t>(b.x >> 16));
    const float f2 = bf16_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu));
    const float f3 = bf16_to_f32(static_cast<uint16_t>(b.y >> 16));
    reinterpret_cast<uint2*>(out)[i] = make_uint2(f32x2_to_f16x2(f0, f1), f32x2_to_f16x2(f2, f3));
}

__global__ void __launch_bounds__(256, 4)
mix_bf16_to_f16_scalar_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float f = bf16_to_f32(in[i]);
    out[i] = static_cast<uint16_t>(f32x2_to_f16x2(f, 0.0f) & 0xFFFFu);
}

}  // namespace

void mix_mad1_dequant_to_f16_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    uint16_t* d_w_f16,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (N <= 0 || K <= 0 || (N % 16) != 0 || (K % kBlockK) != 0 || !d_codes || !d_scale || !d_w_f16) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>(K / kBlockK));
    if (group_bf16_scale) {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<2, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<3, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<4, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<5, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<2, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<3, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<4, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<5, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            default: break;
        }
    }
}

void mix_f32_to_f16_f32(const float* d_in, uint16_t* d_out, int n, void* stream) {
    if (n <= 0 || !d_in || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n16 = (n + 15) >> 4;
    hipLaunchKernelGGL(
        mix_f32_to_f16_kernel,
        dim3(static_cast<unsigned>((n16 + 255) / 256)),
        dim3(256),
        0, s,
        d_in, d_out, n);
}

namespace {
inline int mix_active_gpu_cu_count() noexcept {
    static std::atomic<int> cached_cus[64]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        return 60;
    }
    int cus = cached_cus[dev].load(std::memory_order_relaxed);
    if (cus > 0) return cus;
    int queried = 0;
    if (hipDeviceGetAttribute(&queried, hipDeviceAttributeMultiprocessorCount, dev) == hipSuccess && queried > 0) {
        cached_cus[dev].store(queried, std::memory_order_relaxed);
        return queried;
    }
    return 60;
}
}  // namespace

void mix_f16_wmma_gemm_f32(
    const uint16_t* d_x_f16,
    const uint16_t* d_w_f16,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || !d_x_f16 || !d_w_f16 || !d_y_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (env_mix_wmma_64x32()) {
        const int wg_128 = ((N + 127) / 128) * ((M + 127) / 128);
        // Model- and GPU-agnostic tail-effect threshold: 1.6x active CU count (96 on 60-CU gfx1101).
        const int cu_count = mix_active_gpu_cu_count();
        const int tail_wg_thresh = (cu_count * 8 + 4) / 5;
        if (M < 128 || N < 128 || wg_128 < tail_wg_thresh) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 63) / 64));
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_64x32_v2_kernel,
                grid,
                dim3(128),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
            return;
        }
    }
    if (M >= 128 && N >= 128) {
        if (env_mix_pf_hipblaslt_f16() && try_hipblaslt_f16_gemm_to_f32(d_x_f16, d_w_f16, d_y_f32, M, N, K, s)) {
            return;
        }
        const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        if (env_mix_pf_wmma_v3()) {
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_128x128_v3_kernel,
                grid,
                dim3(256),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
        } else if (env_mix_pf_wmma_v2()) {
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_128x128_v2_kernel,
                grid,
                dim3(256),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
        } else {
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_128x128_kernel,
                grid,
                dim3(256),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
    hipLaunchKernelGGL(
        mix_f16_wmma_gemm_kernel,
        grid,
        dim3(128),
        0, s,
        d_x_f16, d_w_f16, d_y_f32, M, N, K);
}

void mix_hc_norm_f32_f16(
    const float* d_h,
    const float* d_w,
    int N,
    int hc,
    int D,
    float eps,
    float* d_hn_f32,
    uint16_t* d_hn_f16,
    void* stream) {
    if (N <= 0 || hc <= 0 || D <= 0 || !d_h || !d_w || !d_hn_f32 || !d_hn_f16) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_hc_norm_f32_f16_kernel,
        dim3(static_cast<unsigned>(N), static_cast<unsigned>(hc)),
        dim3(256),
        0, s,
        d_h, d_w, hc, D, eps, d_hn_f32, d_hn_f16);
}

void mix_hc_down_act_f16(
    const float* d_t,
    uint16_t* d_t_f16,
    int N,
    int rank,
    int hc,
    void* stream) {
    if (N <= 0 || rank <= 0 || hc <= 0 || !d_t || !d_t_f16) return;
    const int64_t total4_64 = (static_cast<int64_t>(N) * static_cast<int64_t>(rank)) >> 2;
    if (total4_64 <= 0 || total4_64 > INT32_MAX) return;
    const int total4 = static_cast<int>(total4_64);
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_hc_down_act_f16_kernel,
        dim3(static_cast<unsigned>((static_cast<uint64_t>(total4) + 255u) / 256u)),
        dim3(256),
        0, s,
        d_t, d_t_f16, total4, 1.0f / static_cast<float>(hc));
}

void mix_pf_moe_combine_hc_inject_f32(
    float* d_h,
    const float* d_dn_out,
    const int32_t* d_tok_slots,
    const float* d_rw,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int n,
    int top_k,
    int hc,
    int D,
    void* stream) {
    const int D4 = D >> 2;
    if (n <= 0 || D4 <= 0 || hc <= 0 || top_k < 0 || !d_h || !d_dn_out || !d_tok_slots || !d_rw || !d_shared || !d_sg || !d_raw) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_pf_moe_combine_hc_inject_kernel,
        dim3(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(n)),
        dim3(256),
        0, s,
        d_h, d_dn_out, d_tok_slots, d_rw, d_shared, d_sg, d_raw, n, top_k, hc, D);
}

void mix_bf16_to_f16_f32(const uint16_t* d_in, uint16_t* d_out, int n, void* stream) {
    if (n <= 0 || !d_in || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool aligned8 = (((reinterpret_cast<uintptr_t>(d_in) | reinterpret_cast<uintptr_t>(d_out)) & 7u) == 0u);
    if (aligned8 && (n & 3) == 0) {
        const int n4 = n >> 2;
        hipLaunchKernelGGL(
            mix_bf16_to_f16_kernel,
            dim3(static_cast<unsigned>((n4 + 255) / 256)),
            dim3(256),
            0, s,
            d_in, d_out, n4);
    } else {
        hipLaunchKernelGGL(
            mix_bf16_to_f16_scalar_kernel,
            dim3(static_cast<unsigned>((n + 255) / 256)),
            dim3(256),
            0, s,
            d_in, d_out, n);
    }
}

}  // namespace strata::kernels
