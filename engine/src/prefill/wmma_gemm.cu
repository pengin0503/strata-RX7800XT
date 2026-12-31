// src/prefill/wmma_gemm.cu - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill (gfx1100/gfx1101).
//
// Computes Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA intrinsics:
//   * X is T x K row-major (leading dim K), fp16 or bf16
//   * W is N x K row-major (leading dim K), fp16 or bf16
//   * Y is T x N row-major with leading dimension ldy >= N, fp32
//
// Hardware: AMD RDNA3 (gfx1100/gfx1101, Wave32, 64 KiB LDS/CU, 64 MiB MALL)
//   * v_wmma_f32_16x16x16_f16_w32 / v_wmma_f32_16x16x16_bf16_w32
//   * Tile variants:
//       1. gemm_wmma_16x16_1w: 1 wave (32 threads), 16T x 16N x 16K tile, zero LDS/barriers, small T/N.
//       2. gemm_wmma_64x64_4w: 4 waves (128 threads), 64T x 64N x 16K tile, bank-conflict-free LDS for W.
//       3. gemm_wmma_v2_64x128x32: 8 waves (256 threads), 64T x 128N x 32K, 30 KiB LDS (2 WG/CU on gfx1101).

#include "wmma_gemm.h"

#include <hip/hip_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/prefill/shared_pfg.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "strata/kernels/gfx_arch.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp"
#endif

// STRATA_WMMA_GFX11 is defined by the BUILD (CMakeLists.txt, from CMAKE_HIP_ARCHITECTURES), not inferred
// from compiler macros, so host and device passes agree uniformly.
#if defined(STRATA_WMMA_GFX11)

using v8fp32 = float __attribute__((ext_vector_type(8)));

// RDNA3 (gfx1101) Wave32 & LDS hardware invariants.
constexpr int kGfx1101WaveSize = 32;
constexpr size_t kGfx1101LdsMaxBytes = 65536;  // 64 KiB LDS per CU
constexpr int kLdsPadHalf = 8;                 // +16 B padding: preserves uint4 alignment & avoids 32-bank conflicts
static_assert(128 % kGfx1101WaveSize == 0 && 256 % kGfx1101WaveSize == 0, "gfx1101 Wave32 threadblock multiple");

// Wave AA (AA-7): RDNA3 gfx1101 WMMA tile swizzling (GroupSize=8) + s_setprio(1/0) wave priority hints.
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
#define STRATA_RDNA3_WMMA_SETPRIO(prio) __builtin_amdgcn_s_setprio((prio))
#else
#define STRATA_RDNA3_WMMA_SETPRIO(prio) ((void) 0)
#endif

template <int GroupSize = 8>
__device__ __forceinline__ void rdna3_swizzle_tile_id(
    int bx, int by, int grid_x, int grid_y, int& out_m_blk, int& out_n_blk) {
    const int64_t linear = (int64_t) by * grid_x + bx;
    const int64_t blocks_per_group = (int64_t) GroupSize * grid_x;
    const int64_t group_id = linear / blocks_per_group;
    const int first_m = (int) (group_id * GroupSize);
    const int group_m = min(GroupSize, grid_y - first_m);
    const int64_t rem = linear - group_id * blocks_per_group;
    out_m_blk = first_m + (int) (rem % group_m);
    out_n_blk = (int) (rem / group_m);
}

static bool strata_wmma_gfx11_device(bool only_gfx1101 = false) {
    static std::atomic<int> cache[64];   // 0 unknown, 1 gfx11, 2 no, 3 gfx1101 Wave32
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) {
        (void) hipGetLastError();
        return false;
    }
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        const bool got = hipGetDeviceProperties(&prop, dev) == hipSuccess;
        if (!got) (void) hipGetLastError();
        const bool ok = got && strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
        const bool exact = ok && prop.warpSize == 32 && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101");
        c = exact ? 3 : ok ? 1 : 2;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 3 || (!only_gfx1101 && c == 1);
}

bool strata_pf_padded_gemm_available() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata_wmma_gfx11_device() || strata::kernels::hip_unsloth::hip_wmma_device_available();
#else
    return strata_wmma_gfx11_device();
#endif
}

template <typename ElemT>
struct WmmaTraits;

template <>
struct WmmaTraits<_Float16> {
    using vec_t = _Float16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
using wmma_bf16_v16_short = short __attribute__((ext_vector_type(16)));
using wmma_bf16_v16_bf16  = __bf16 __attribute__((ext_vector_type(16)));

template <typename A, typename B, typename C>
__device__ __forceinline__ auto wmma_bf16_w32_adapt(A a, B b, C c, int)
    -> decltype(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C wmma_bf16_w32_adapt(A a, B b, C c, long) {
    using AltT = typename std::conditional<std::is_same<A, wmma_bf16_v16_short>::value,
                                           wmma_bf16_v16_bf16, wmma_bf16_v16_short>::type;
    AltT aa, bb;
    __builtin_memcpy(&aa, &a, sizeof(aa));
    __builtin_memcpy(&bb, &b, sizeof(bb));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C wmma_bf16_w32(A a, B b, C c) {
    return wmma_bf16_w32_adapt(a, b, c, 0);
}
#endif

template <>
struct WmmaTraits<__bf16> {
    using vec_t = __bf16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return wmma_bf16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

// WGP-safe LDS-only barrier: prevents ROCm 10.2 clang from dropping lgkmcnt(0) / s_wait_dscnt
// before s_barrier in WGP mode on gfx11/gfx12.
static __device__ __forceinline__ void hip_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Shared device helpers (deduplicated across 16x16_1w, 64x64_4w, and v2_64x128x32).
template <typename ElemT>
__device__ __forceinline__ typename WmmaTraits<ElemT>::vec_t load_frag_row(
    const uint16_t* __restrict__ src, int row, int64_t limit, int64_t stride, int k_tile) {
    typename WmmaTraits<ElemT>::vec_t frag;
    if (row < limit) {
        __builtin_memcpy(&frag, src + (int64_t) row * stride + k_tile, sizeof(frag));
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) frag[i] = 0;
    }
    return frag;
}

template <typename ElemT>
__device__ __forceinline__ typename WmmaTraits<ElemT>::vec_t load_lds_vec16(const ElemT* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(typename WmmaTraits<ElemT>::vec_t, ab);
}

__device__ __forceinline__ void store_wmma_tile(
    const v8fp32& acc, float* __restrict__ Y, int m_base, int n_base,
    int64_t T, int64_t N, int64_t ldy, float beta, int lane_lo, int lane_hi) {
    const int out_n = n_base + lane_lo;
    if (out_n >= N) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int out_m = m_base + 2 * i + lane_hi;
        if (out_m < T) {
            float* dst = Y + (int64_t) out_m * ldy + out_n;
            *dst = (beta == 0.0f) ? acc[i] : (beta * (*dst) + acc[i]);
        }
    }
}

// Coalesced 4-tile (16x64) epilogue: hoists bounds and beta==0 checks for interior tiles
// so all 4 contiguous 64-byte half-wave stores share one row-pointer calculation per i.
__device__ __forceinline__ void store_wmma_tile_x4(
    const v8fp32 (&acc)[4], float* __restrict__ Y, int m_base, int n_base,
    int64_t T, int64_t N, int64_t ldy, float beta, int lane_lo, int lane_hi) {
    if (m_base + 15 < T && n_base + 63 < N) {
        const int64_t stride2 = 2 * ldy;
        float* row_ptr = Y + (int64_t) (m_base + lane_hi) * ldy + (n_base + lane_lo);
        if (beta == 0.0f) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                row_ptr[0]  = acc[0][i];
                row_ptr[16] = acc[1][i];
                row_ptr[32] = acc[2][i];
                row_ptr[48] = acc[3][i];
                row_ptr += stride2;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                row_ptr[0]  = fmaf(beta, row_ptr[0],  acc[0][i]);
                row_ptr[16] = fmaf(beta, row_ptr[16], acc[1][i]);
                row_ptr[32] = fmaf(beta, row_ptr[32], acc[2][i]);
                row_ptr[48] = fmaf(beta, row_ptr[48], acc[3][i]);
                row_ptr += stride2;
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        store_wmma_tile(acc[j], Y, m_base, n_base + j * 16, T, N, ldy, beta, lane_lo, lane_hi);
    }
}

// ===========================================================================
// Variant 1: 16x16_1w - Single-wave kernel for small T / N (zero LDS).
// ===========================================================================
template <typename ElemT>
__global__ void __launch_bounds__(kGfx1101WaveSize, 8) gemm_wmma_16x16_1w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    const int m_tile = blockIdx.y * 16;
    const int n_tile = blockIdx.x * 16;
    if (m_tile >= T || n_tile >= N) return;

    const int lane = threadIdx.x;   // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    v8fp32 c_acc = {0, 0, 0, 0, 0, 0, 0, 0};
    const int m_row = m_tile + lane_lo;
    const int n_row = n_tile + lane_lo;
    const uint16_t* x_row_ptr = (m_row < T) ? (X + (int64_t) m_row * K) : nullptr;
    const uint16_t* w_row_ptr = (n_row < N) ? (W + (int64_t) n_row * K) : nullptr;

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        typename WmmaTraits<ElemT>::vec_t a_frag{}, b_frag{};
        if (x_row_ptr) __builtin_memcpy(&a_frag, x_row_ptr + k_tile, sizeof(a_frag));
        if (w_row_ptr) __builtin_memcpy(&b_frag, w_row_ptr + k_tile, sizeof(b_frag));
        c_acc = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc);
    }
    store_wmma_tile(c_acc, Y, m_tile, n_tile, T, N, ldy, beta, lane_lo, lane_hi);
}

// ===========================================================================
// Variant 2: 64x64_4w - 4 waves per block (128 threads), 64T x 64N tile.
// Double-buffered bank-conflict-free LDS tile for W (6 KiB total <= 64 KiB/CU).
// ===========================================================================
template <typename ElemT, bool Swizzle = false>
__global__ void __launch_bounds__(128, 4) gemm_wmma_64x64_4w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    }
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 64;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;   // 0..127
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Bank-conflict-free padded LDS stride: 16 + 8 = 24 halfs (48 B, 16 B aligned for uint4).
    constexpr int kLdsKStride = 16 + kLdsPadHalf;
    alignas(16) __shared__ ElemT b_lds[2][64][kLdsKStride];
    static_assert(sizeof(b_lds) <= kGfx1101LdsMaxBytes, "gemm_wmma_64x64_4w LDS exceeds gfx1101 64 KiB/CU");

    const int row_in_tile = tid >> 1;     // 0..63
    const int k_sub = (tid & 1) << 3;     // 0 or 8
    const int actual_n = n_tile + row_in_tile;
    const uint16_t* w_row_ptr = (actual_n < N) ? (W + (int64_t) actual_n * K + k_sub) : nullptr;

    auto load_w_into_lds = [&](int buf, int k_tile) {
        uint4 val = {0, 0, 0, 0};
        if (w_row_ptr && k_tile + k_sub < K) {
            val = *reinterpret_cast<const uint4*>(w_row_ptr + k_tile);
        }
        *reinterpret_cast<uint4*>(&b_lds[buf][row_in_tile][k_sub]) = val;
    };

    load_w_into_lds(0, 0);
    hip_lds_barrier();

    const int m_row = m_tile + wave_id * 16 + lane_lo;
    const uint16_t* x_row_ptr = (m_row < T) ? (X + (int64_t) m_row * K) : nullptr;
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        const int next_buf = 1 - cur_buf;
        const bool more = (k_tile + 16 < K);
        if (more) load_w_into_lds(next_buf, k_tile + 16);

        vec_t a_frag{};
        if (x_row_ptr) __builtin_memcpy(&a_frag, x_row_ptr + k_tile, sizeof(a_frag));
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const vec_t b_frag = load_lds_vec16<ElemT>(&b_lds[cur_buf][j * 16 + lane_lo][0]);
            c_acc[j] = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc[j]);
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }

        if (more) {
            hip_lds_barrier();
            cur_buf = next_buf;
        }
    }

    const int m_tile_wave = m_tile + wave_id * 16;
    store_wmma_tile_x4(c_acc, Y, m_tile_wave, n_tile, T, N, ldy, beta, lane_lo, lane_hi);
}

// ===========================================================================
// W2-2 (opt-in STRATA_WMMA_GEMM_V2=1|2): 64x128x32, 8 waves (256 threads),
// A/B double-buffered LDS (30.0 KiB total -> 2 WG/CU on gfx1101).
// ===========================================================================
template <typename ElemT, bool Swizzle = false>
__global__ void __launch_bounds__(256, 2) gemm_wmma_v2_64x128x32(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    }
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 128;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 5;   // 0..7
    const int wm = wave_id >> 1;    // 0..3
    const int wn = wave_id & 1;     // 0..1
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Double-buffered padded LDS: A [2][64][40] (10 KiB) + B [2][128][40] (20 KiB) = 30.0 KiB
    constexpr int kLdsK32Stride = 32 + kLdsPadHalf;
    alignas(16) __shared__ ElemT a_lds[2][64][kLdsK32Stride];
    alignas(16) __shared__ ElemT b_lds[2][128][kLdsK32Stride];
    static_assert(sizeof(a_lds) + sizeof(b_lds) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_v2_64x128x32 LDS exceeds gfx1101 64 KiB/CU");
    static_assert(2 * (sizeof(a_lds) + sizeof(b_lds)) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_v2_64x128x32 must fit 2 WG/CU in gfx1101 64 KiB LDS");

    const int row0 = tid >> 2;         // 0..63
    const int col = (tid & 3) << 3;    // 0, 8, 16, 24
    const int actual_m = m_tile + row0;
    const int actual_n0 = n_tile + row0;
    const int actual_n1 = n_tile + row0 + 64;
    const uint16_t* x_ptr = (actual_m < T) ? (X + (int64_t) actual_m * K + col) : nullptr;
    const uint16_t* w0_ptr = (actual_n0 < N) ? (W + (int64_t) actual_n0 * K + col) : nullptr;
    const uint16_t* w1_ptr = (actual_n1 < N) ? (W + (int64_t) actual_n1 * K + col) : nullptr;

    auto load_ab = [&](int buf, int k_tile) {
        const bool k_ok = (k_tile + col < K);
        uint4 va = {0, 0, 0, 0}, vb0 = {0, 0, 0, 0}, vb1 = {0, 0, 0, 0};
        if (x_ptr && k_ok)  va  = *reinterpret_cast<const uint4*>(x_ptr + k_tile);
        if (w0_ptr && k_ok) vb0 = *reinterpret_cast<const uint4*>(w0_ptr + k_tile);
        if (w1_ptr && k_ok) vb1 = *reinterpret_cast<const uint4*>(w1_ptr + k_tile);
        *reinterpret_cast<uint4*>(&a_lds[buf][row0][col]) = va;
        *reinterpret_cast<uint4*>(&b_lds[buf][row0][col]) = vb0;
        *reinterpret_cast<uint4*>(&b_lds[buf][row0 + 64][col]) = vb1;
    };

    load_ab(0, 0);
    hip_lds_barrier();

    const int m_lds = wm * 16 + lane_lo;
    const int n_lds = wn * 64 + lane_lo;
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 32) {
        const int next_buf = 1 - cur_buf;
        const bool more = (k_tile + 32 < K);
        if (more) load_ab(next_buf, k_tile + 32);
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const vec_t a_frag = load_lds_vec16<ElemT>(&a_lds[cur_buf][m_lds][ks]);
            const vec_t b0 = load_lds_vec16<ElemT>(&b_lds[cur_buf][n_lds + 0][ks]);
            const vec_t b1 = load_lds_vec16<ElemT>(&b_lds[cur_buf][n_lds + 16][ks]);
            c_acc[0] = WmmaTraits<ElemT>::mma(a_frag, b0, c_acc[0]);
            const vec_t b2 = load_lds_vec16<ElemT>(&b_lds[cur_buf][n_lds + 32][ks]);
            c_acc[1] = WmmaTraits<ElemT>::mma(a_frag, b1, c_acc[1]);
            const vec_t b3 = load_lds_vec16<ElemT>(&b_lds[cur_buf][n_lds + 48][ks]);
            c_acc[2] = WmmaTraits<ElemT>::mma(a_frag, b2, c_acc[2]);
            c_acc[3] = WmmaTraits<ElemT>::mma(a_frag, b3, c_acc[3]);
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            hip_lds_barrier();
            cur_buf = next_buf;
        }
    }

    const int m_tile_wave = m_tile + wm * 16;
    const int n_tile_wave = n_tile + wn * 64;
    store_wmma_tile_x4(c_acc, Y, m_tile_wave, n_tile_wave, T, N, ldy, beta, lane_lo, lane_hi);
}

// ===========================================================================
// Wave AA (AA-7, opt-in STRATA_RDNA3_WMMA_SWIZZLE=1): 64x128x64, 8 waves (256 threads),
// single-buffered padded LDS (27.0 KiB <= 31.5 KiB -> 2 WG/CU = 4 waves/SIMD on gfx1101),
// GroupSize=8 vertical tile swizzling, and s_setprio(1/0) bracketing WMMA K-loops.
// ===========================================================================
template <typename ElemT>
__global__ void __launch_bounds__(256, 2) gemm_wmma_rdna3_sb_64x128x64(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 128;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 5;   // 0..7
    const int wm = wave_id >> 1;    // 0..3
    const int wn = wave_id & 1;     // 0..1
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Single-buffered padded LDS: A [64][72] (9.0 KiB) + B [128][72] (18.0 KiB) = 27.0 KiB (<= 31.5 KiB).
    constexpr int kLdsK64Stride = 64 + kLdsPadHalf;
    alignas(16) __shared__ ElemT a_lds[64][kLdsK64Stride];
    alignas(16) __shared__ ElemT b_lds[128][kLdsK64Stride];
    static_assert(sizeof(a_lds) + sizeof(b_lds) <= 32256,
                  "gemm_wmma_rdna3_sb_64x128x64 LDS exceeds 31.5 KiB single-buffered target");
    static_assert(2 * (sizeof(a_lds) + sizeof(b_lds)) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_rdna3_sb_64x128x64 must fit 2 WG/CU in gfx1101 64 KiB LDS");

    const int r32 = tid >> 3;          // 0..31
    const int c8 = (tid & 7) << 3;     // 0, 8, 16, 24, 32, 40, 48, 56
    const int am0 = m_tile + r32, am1 = m_tile + r32 + 32;
    const int an0 = n_tile + r32, an1 = n_tile + r32 + 32;
    const int an2 = n_tile + r32 + 64, an3 = n_tile + r32 + 96;
    const uint16_t* xa0_ptr = (am0 < T) ? (X + (int64_t) am0 * K + c8) : nullptr;
    const uint16_t* xa1_ptr = (am1 < T) ? (X + (int64_t) am1 * K + c8) : nullptr;
    const uint16_t* wb0_ptr = (an0 < N) ? (W + (int64_t) an0 * K + c8) : nullptr;
    const uint16_t* wb1_ptr = (an1 < N) ? (W + (int64_t) an1 * K + c8) : nullptr;
    const uint16_t* wb2_ptr = (an2 < N) ? (W + (int64_t) an2 * K + c8) : nullptr;
    const uint16_t* wb3_ptr = (an3 < N) ? (W + (int64_t) an3 * K + c8) : nullptr;

    uint4 ra0 = {0, 0, 0, 0}, ra1 = {0, 0, 0, 0};
    uint4 rb0 = {0, 0, 0, 0}, rb1 = {0, 0, 0, 0}, rb2 = {0, 0, 0, 0}, rb3 = {0, 0, 0, 0};

    auto load_gmem = [&](int k_tile) {
        const bool k_ok = (k_tile + c8 < K);
        ra0 = (xa0_ptr && k_ok) ? *reinterpret_cast<const uint4*>(xa0_ptr + k_tile) : uint4{0, 0, 0, 0};
        ra1 = (xa1_ptr && k_ok) ? *reinterpret_cast<const uint4*>(xa1_ptr + k_tile) : uint4{0, 0, 0, 0};
        rb0 = (wb0_ptr && k_ok) ? *reinterpret_cast<const uint4*>(wb0_ptr + k_tile) : uint4{0, 0, 0, 0};
        rb1 = (wb1_ptr && k_ok) ? *reinterpret_cast<const uint4*>(wb1_ptr + k_tile) : uint4{0, 0, 0, 0};
        rb2 = (wb2_ptr && k_ok) ? *reinterpret_cast<const uint4*>(wb2_ptr + k_tile) : uint4{0, 0, 0, 0};
        rb3 = (wb3_ptr && k_ok) ? *reinterpret_cast<const uint4*>(wb3_ptr + k_tile) : uint4{0, 0, 0, 0};
    };

    auto store_lds = [&]() {
        *reinterpret_cast<uint4*>(&a_lds[r32][c8]) = ra0;
        *reinterpret_cast<uint4*>(&a_lds[r32 + 32][c8]) = ra1;
        *reinterpret_cast<uint4*>(&b_lds[r32][c8]) = rb0;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 32][c8]) = rb1;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 64][c8]) = rb2;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 96][c8]) = rb3;
    };

    load_gmem(0);
    store_lds();
    hip_lds_barrier();

    const int m_lds = wm * 16 + lane_lo;
    const int n_lds = wn * 64 + lane_lo;

    for (int k_tile = 0; k_tile < K; k_tile += 64) {
        const bool more = (k_tile + 64 < K);
        if (more) load_gmem(k_tile + 64);

        STRATA_RDNA3_WMMA_SETPRIO(1);
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const vec_t a_frag = load_lds_vec16<ElemT>(&a_lds[m_lds][ks]);
            const vec_t b0 = load_lds_vec16<ElemT>(&b_lds[n_lds + 0][ks]);
            const vec_t b1 = load_lds_vec16<ElemT>(&b_lds[n_lds + 16][ks]);
            c_acc[0] = WmmaTraits<ElemT>::mma(a_frag, b0, c_acc[0]);
            const vec_t b2 = load_lds_vec16<ElemT>(&b_lds[n_lds + 32][ks]);
            c_acc[1] = WmmaTraits<ElemT>::mma(a_frag, b1, c_acc[1]);
            const vec_t b3 = load_lds_vec16<ElemT>(&b_lds[n_lds + 48][ks]);
            c_acc[2] = WmmaTraits<ElemT>::mma(a_frag, b2, c_acc[2]);
            c_acc[3] = WmmaTraits<ElemT>::mma(a_frag, b3, c_acc[3]);
        }
        STRATA_RDNA3_WMMA_SETPRIO(0);

        if (more) {
            hip_lds_barrier();
            store_lds();
            hip_lds_barrier();
        }
    }

    const int m_tile_wave = m_tile + wm * 16;
    const int n_tile_wave = n_tile + wn * 64;
    store_wmma_tile_x4(c_acc, Y, m_tile_wave, n_tile_wave, T, N, ldy, beta, lane_lo, lane_hi);
}

static inline int parse_env_int(const char* name, int fallback = 0) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (errno == ERANGE || end == v) return fallback;
    if (parsed < INT_MIN) return INT_MIN;
    if (parsed > INT_MAX) return INT_MAX;
    return (int) parsed;
}

// Opt-in (default OFF, ΔKLD=0.0 when unset) RDNA3 GroupSize=8 tile swizzling + s_setprio(1/0) + single-buffered LDS.
static inline int rdna3_wmma_swizzle_mode() {
    return parse_env_int("STRATA_RDNA3_WMMA_SWIZZLE", 0);
}

static inline bool rdna3_wmma_swizzle_enabled() {
    return rdna3_wmma_swizzle_mode() > 0;
}

static inline int wmma_gemm_v2_mode() {
    return parse_env_int("STRATA_WMMA_GEMM_V2", 0);
}

// Opt-in (default OFF, ΔKLD=0) small-M / Split-K tile dispatch hints for 60-CU gfx1101.
static inline bool wmma_splitk_hints_enabled() {
    return parse_env_int("STRATA_WMMA_SPLITK_HINTS", 0) > 0;
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
static inline bool wmma_use_unsloth() {
    return parse_env_int("STRATA_WMMA_UNSLOTH", 0) > 0;
}
#endif

template <typename ElemT>
static inline bool strata_wmma_gemm_dispatch(const uint16_t* X, const uint16_t* W, float* Y,
                                             int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                             void* stream) {
    if (!X || !W || !Y || T <= 0 || N <= 0 || K <= 0) return false;
    if (T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    if (K % 16 != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N || ldy > (1LL << 30)) return false;

    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool aligned16 = ((((uintptr_t) X | (uintptr_t) W) & 15u) == 0);
    const bool swizzle = (aligned16 && T >= 16 && N >= 32) ? rdna3_wmma_swizzle_enabled() : false;
    if (swizzle && aligned16 && T >= 32 && N >= 64 && (K % 64 == 0)) {
        dim3 block(256);
        dim3 grid((uint32_t) ((N + 127) / 128), (uint32_t) ((T + 63) / 64), 1);
        gemm_wmma_rdna3_sb_64x128x64<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        return hipGetLastError() == hipSuccess;
    }
    if (aligned16 && T >= 32 && N >= 64 && (K % 32 == 0) && wmma_gemm_v2_mode() >= 1) {
        dim3 block(256);
        dim3 grid((uint32_t) ((N + 127) / 128), (uint32_t) ((T + 63) / 64), 1);
        if (swizzle) {
            gemm_wmma_v2_64x128x32<ElemT, true><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        } else {
            gemm_wmma_v2_64x128x32<ElemT, false><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        }
        return hipGetLastError() == hipSuccess;
    }

    // Opt-in small-M tile hint: for 16 <= T < 32 with wide N >= 64, 64x64_4w gives 4x better W reuse in LDS.
    if (aligned16 && ((T >= 32 && N >= 32) || (T >= 16 && N >= 64 && K >= 1024 && wmma_splitk_hints_enabled()))) {
        dim3 block(128);
        dim3 grid((uint32_t) ((N + 63) / 64), (uint32_t) ((T + 63) / 64), 1);
        if (swizzle) {
            gemm_wmma_64x64_4w<ElemT, true><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        } else {
            gemm_wmma_64x64_4w<ElemT, false><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        }
    } else {
        dim3 block(kGfx1101WaveSize);
        dim3 grid((uint32_t) ((N + 15) / 16), (uint32_t) ((T + 15) / 16), 1);
        gemm_wmma_16x16_1w<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
    }
    return hipGetLastError() == hipSuccess;
}

// gfx1101 rocBLAS BSS MT128x32x16 GSU3 distributes successive 16-element
// chunks cyclically. Keep that FP32 FMA order and the PostGSU3 sum. Four
// lanes own one output, with three active partials and no global workspace.
template<int K, int Cols>
static __global__ void __launch_bounds__(128, 4) narrow_gsu3(const uint16_t* X, int ldx, const uint16_t* W, const uint16_t* B, float* Y, int T) {
    const int lane = threadIdx.x & 3;
    const int64_t out = (int64_t) blockIdx.x * 32 + (threadIdx.x >> 2);
    const int64_t t = out / Cols;
    if (t >= T) return;
    const uint16_t* x = X + (size_t) t * ldx;
    static_assert(Cols == 4 || Cols == 64);
    // One 128-thread block per 32 columns. The A/B choice is uniform.
    const int col = (int) (out % Cols);
    const uint16_t* w = col < 32 ? W + (size_t) col * K : B + (size_t) (col - 32) * K;
    float acc = 0.f;
    if (lane < 3) {
        for (int k = 16 * lane; k < K; k += 48) {
            uint32_t a[8], b[8];
            __builtin_memcpy(a, x + k, sizeof(a));
            __builtin_memcpy(b, w + k, sizeof(b));
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(__uint_as_float(a[i] << 16), __uint_as_float(b[i] << 16), acc);
                acc = fmaf(__uint_as_float(a[i] & 0xffff0000u), __uint_as_float(b[i] & 0xffff0000u), acc);
            }
        }
    }
    const float second = __shfl(acc, 1, 4);
    const float third = __shfl(acc, 2, 4);
    if (!lane) Y[out] = (acc + second) + third;
}

bool strata_pf_inject4_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y,
                            int64_t T, int64_t K, void* stream) {
    if (!X || !W || !Y || T < 64 || T > (1 << 20) || (K != 8192 && K != 10240) ||
        ldx < K || ldx > (1LL << 30) || !strata_wmma_gfx11_device(true)) return false;
    const unsigned grid = (unsigned)((T + 7) / 8);
    const auto s = static_cast<hipStream_t>(stream);
    if (K == 8192) narrow_gsu3<8192, 4><<<grid, 128, 0, s>>>(X, (int)ldx, W, nullptr, Y, (int)T);
    else narrow_gsu3<10240, 4><<<grid, 128, 0, s>>>(X, (int)ldx, W, nullptr, Y, (int)T);
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gdn_ab_bf16(const uint16_t* X, const uint16_t* A, const uint16_t* B,
                           float* Y, int64_t T, void* stream) {
    if (!X || !A || !B || !Y || T < 64 || T > (1 << 20) || !strata_wmma_gfx11_device(true)) return false;
    const char* wmma_env = std::getenv("STRATA_PF_BF16_WMMA");
    const bool use_wmma = (!wmma_env || wmma_env[0] != '0') &&
                          (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(A) |
                             reinterpret_cast<uintptr_t>(B)) & 15u) == 0u);
    if (use_wmma) {
        if (strata_pf_gdn_ab_wmma_launch(X, A, B, Y, T, stream)) return true;
    }
    narrow_gsu3<2048, 64><<<(unsigned)(2 * T), 128, 0, static_cast<hipStream_t>(stream)>>>(
        X, 2048, A, B, Y, (int)T);
    return hipGetLastError() == hipSuccess;
}

// Accept only the baseline's native BF16 64x64 four-wave variant. A
// suffix may change hipBLASLt's selected algorithm, so never shorten a
// matrix and then let a generic GEMM select a different implementation.
bool strata_wmma_qsa_query_bf16(const uint16_t* x, const uint16_t* w, float* y, int64_t t, void* stream) {
    const char* enabled = std::getenv("STRATA_WMMA_GEMM");
    const char* bf16 = std::getenv("STRATA_WMMA_BF16");
    if (!enabled || std::strcmp(enabled, "1") || (bf16 && std::strcmp(bf16, "1")) ||
        !x || !w || !y || ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y)) & 15u) ||
        t < 64 || t > (1LL << 30) || rdna3_wmma_swizzle_enabled() || wmma_gemm_v2_mode() > 0 ||
        !strata_wmma_gfx11_device(true)) return false;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (wmma_use_unsloth()) return false;
#endif
    return strata_wmma_gemm_dispatch<__bf16>(x, w, y, t, 512, 2048, 512, 0.f, stream);
}

bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (wmma_use_unsloth() || !strata_wmma_gfx11_device()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
    }
#endif
    return strata_wmma_gemm_dispatch<_Float16>(X, W, Y, T, N, K, ldy, beta, stream);
}

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (wmma_use_unsloth() || !strata_wmma_gfx11_device()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
    }
#endif
    return strata_wmma_gemm_dispatch<__bf16>(X, W, Y, T, N, K, ldy, beta, stream);
}

// ===========================================================================
// S23 (opt-in STRATA_PF_GEMM=1): grouped-order prompt projection WMMA kernels.
// ===========================================================================
#include "wmma_gemm_pfg.cuh"
#include "wmma_gemm_shared_pfg.cuh"

bool strata_pf_shared_pfg_available() { return strata_wmma_gfx11_device(true); }

bool strata_pf_shared_pfg_f16(const uint16_t* x, const uint16_t* wg, const uint16_t* wu, uint16_t* h,
                             int64_t t, int64_t ldw, void* stream) {
    using namespace strata::prefill::shared_pfg;
    if (!x || !wg || !wu || !h || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(wg) |
                                   reinterpret_cast<uintptr_t>(wu)) & 15u) != 0u) return false;
    if (t <= 0 || !shape(t, kFeatures, kInput, INT64_MAX, ldw == weight_stride(true)) ||
        (ldw != weight_stride(false) && ldw != weight_stride(true)) || !strata_pf_shared_pfg_available()) return false;
    const int64_t grid64 = ((t + kM - 1) / kM) * (kFeatures / kN);
    if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
    const auto grid = (unsigned) grid64;
    const auto s = static_cast<hipStream_t>(stream);
    if (rdna3_wmma_swizzle_mode() >= 2)
        pfg::kernel_shared_pair<true><<<grid, 256, 0, s>>>(
            (const _Float16*) x, (const _Float16*) wg, (const _Float16*) wu, h, (int) t, (int) ldw);
    else
        pfg::kernel_shared_pair<false><<<grid, 256, 0, s>>>(
            (const _Float16*) x, (const _Float16*) wg, (const _Float16*) wu, h, (int) t, (int) ldw);
    return hipGetLastError() == hipSuccess;
}


static inline bool hcdown_validate_grid(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi,
                                        int64_t nd, int64_t ni, const void* lo, const void* inj, int64_t T, int64_t K,
                                        unsigned& grid_out) {
    if (!X || !Wd || !Wi || !lo || !inj || T < 64 || nd < 1 || ni < 0 || K < 64 || K % 64 != 0 || ldx < K || ldx % 8 != 0)
        return false;
    if ((((uintptr_t) X | (uintptr_t) Wd | (uintptr_t) Wi) & 15u) != 0) return false;
    if (T > (1LL << 30) || K > (1LL << 30) || ldx > (1LL << 30) || nd > (1LL << 30) || ni > (1LL << 30) ||
        (nd + ni) > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t grid64 = ((T + pfg::BM - 1) / pfg::BM) * ((nd + ni + 127) / 128);
    if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
    grid_out = (unsigned) grid64;
    return true;
}

bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream) {
    unsigned grid = 0;
    if (!hcdown_validate_grid(X, ldx, Wd, Wi, nd, ni, lo, inj, T, K, grid)) return false;
    pfg::kernel_hcdown<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni,
                                                                            lo, inj, (int) T, (int) K);
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_silu_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                                int64_t ni, uint16_t* lo16, float* inj, int64_t T, int64_t K, float inv_hc,
                                bool out_f16, void* stream) {
    unsigned grid = 0;
    if (!hcdown_validate_grid(X, ldx, Wd, Wi, nd, ni, lo16, inj, T, K, grid)) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool fold_on = (parse_env_int("STRATA_PF_HCDOWN_FOLD", 1) > 0);
    const bool nd_fit = (nd <= 256) ? (nd >= 192) : ((nd % 256) == 0);
    if (fold_on && ni <= 16 && T >= 3840 && nd_fit) {
        const int64_t fgrid64 = ((T + 63) / 64) * ((nd + 255) / 256);
        if (fgrid64 > 0 && fgrid64 <= 0x7FFFFFFFLL) {
            const bool nt_x = (T * K * 2 > (32LL << 20));
            const unsigned fgrid = (unsigned) fgrid64;
            if (out_f16) {
                if (nt_x) pfg::kernel_hcdown_silu_fold_64x256<true, true><<<fgrid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
                else      pfg::kernel_hcdown_silu_fold_64x256<true, false><<<fgrid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
            } else {
                if (nt_x) pfg::kernel_hcdown_silu_fold_64x256<false, true><<<fgrid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
                else      pfg::kernel_hcdown_silu_fold_64x256<false, false><<<fgrid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
            }
            return hipGetLastError() == hipSuccess;
        }
    }
    if (out_f16) {
        pfg::kernel_hcdown_silu<true><<<grid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
    } else {
        pfg::kernel_hcdown_silu<false><<<grid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream) {
    if (!X || !W || !Y || T < 1 || ldx < K || ldx % 8 != 0 || ldx > (1LL << 30) || T > (1LL << 30))
        return false;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u)
        return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t grid64 = 2 * ((T + pfg::HX_BM - 1) / pfg::HX_BM);
    if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
    const unsigned grid = (unsigned) grid64;
    if (N == pfg::HX_N && K == pfg::HX_K) {
        pfg::kernel_hcd_exact<320, 160, 10240><<<grid, pfg::HX_NT, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, W, Y, (int) T);
        return hipGetLastError() == hipSuccess;
    }
    if (N == 256 && K == 8192) {
        pfg::kernel_hcd_exact<256, 128, 8192><<<grid, pfg::HX_NT, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, W, Y, (int) T);
        return hipGetLastError() == hipSuccess;
    }
    return false;
}

bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream) {
    return strata_pf_gemm_f16_ld(X, K, W, K, Y, T, N, K, ldy, beta, stream);
}

bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (!X || !W || !Y || T < 64 || N < 512 || K % pfg::BK != 0 || K < pfg::BK) return false;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldx < K || ldw < K || ldx % 8 != 0 || ldw % 8 != 0 || ldx > (1LL << 30) || ldw > (1LL << 30)) return false;
    if (ldy < N || ldy > (1LL << 30) || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, ldx, W, ldw, Y, T, N, K, ldy, beta, stream);
#else
        return false;
#endif
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
#if defined(__HIP_PLATFORM_AMD__)
    {
        namespace b = strata::gfx1101::cuh_bridge_a;
        const b::PrefillTokenBucket bucket = b::select_prefill_token_bucket(static_cast<uint32_t>(T));
        const b::BucketTileSpec spec = b::get_bucket_tile_spec(bucket);
        if (spec.lds_bytes > 32u * 1024u || spec.scratch_bytes != 0u) return false;
    }
#endif
    const int acc = beta == 1.0f ? 1 : 0;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    const char* bk64_env = std::getenv("STRATA_PF_BK64");
    const bool bk64 = !bk64_env || bk64_env[0] != '0';
    // pfg kernels run at 1 WG/CU and already use GM=8 tile swizzling; reserve s_setprio for mode >= 2.
    const bool setprio = rdna3_wmma_swizzle_mode() >= 2;
    if (N >= 1024 && bk64 && K % 64 == 0) {
        const int64_t grid64 = mt * ((N + 255) / 256);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        // Wave 4D-1: for low-tile / 60-CU tail-wave single GEMMs (g128 <= 16 or 61..68), 2-WG/CU 64x128x64
        // beats 1-WG/CU 128x256x64 by 1.09x-1.81x with 0.0 error on gfx1101 (opt-out STRATA_PF_SB64=0).
        const char* sb64_env = std::getenv("STRATA_PF_SB64");
        const bool sb64_on = !(sb64_env && sb64_env[0] == '0');
        if (sb64_on && ldx == K && ldw == K && (grid64 <= 16 || (grid64 > 60 && grid64 <= 68))) {
            dim3 block(256);
            dim3 g_sb((uint32_t) ((N + 127) / 128), (uint32_t) ((T + 63) / 64), 1);
            gemm_wmma_rdna3_sb_64x128x64<_Float16><<<g_sb, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
            return hipGetLastError() == hipSuccess;
        }
        const unsigned grid = (unsigned) grid64;
        // Wave 4F-A (100% universal, bit-exact): auto-enable NT output stores on wide dense outputs
        // exceeding 64 MiB MALL (N >= 4096, T*N*4 > 64 MiB -> 66.4 -> 69.6 TF, -3.0% to -4.7%).
        const int nt_def = (!acc && N >= 4096 && (int64_t) T * N * 4 > (64LL << 20)) ? 1 : 0;
        const bool nt_y = !acc && (parse_env_int("STRATA_PF_GEMM_NT_Y", nt_def) > 0);
        if (setprio) {
            if (nt_y) pfg::kernel_bk64<true, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
            else      pfg::kernel_bk64<true, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            if (nt_y) pfg::kernel_bk64<false, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
            else      pfg::kernel_bk64<false, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
        }
    } else if (N >= 1024) {
        const int64_t grid64 = mt * ((N + 255) / 256);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        const unsigned grid = (unsigned) grid64;
        if (setprio) {
            pfg::kernel<256, 64, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                            (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            pfg::kernel<256, 64, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                             (int) ldy, acc, (int) ldx, (int) ldw);
        }
    } else {
        const int64_t grid64 = mt * ((N + 127) / 128);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        const unsigned grid = (unsigned) grid64;
        if (setprio) {
            pfg::kernel<128, 32, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                            (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            pfg::kernel<128, 32, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                             (int) ldy, acc, (int) ldx, (int) ldw);
        }
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gemm_f16_grouped(const StrataPfGemmGroupedDesc& in_desc, void* stream) {
    if (in_desc.n_tasks <= 0 || in_desc.n_tasks > StrataPfGemmGroupedDesc::kMaxTasks) return false;
    if (in_desc.N < 128 || in_desc.K < 64 || (in_desc.K % 64) != 0) return false;
    if (!strata_wmma_gfx11_device()) return false;
    StrataPfGemmGroupedDesc d = in_desc;
    int64_t sum_m = 0;
    int max_m = 0;
    const int nt128 = (d.N + 255) / 256;
    int64_t tot128 = 0;
    for (int i = 0; i < d.n_tasks; ++i) {
        auto& tk = d.t[i];
        if (!tk.X || !tk.W || !tk.Y || tk.M <= 0) return false;
        if (((reinterpret_cast<uintptr_t>(tk.X) | reinterpret_cast<uintptr_t>(tk.W)) & 15u) != 0u) return false;
        sum_m += tk.M;
        if (tk.M > max_m) max_m = tk.M;
        tot128 += ((int64_t) tk.M + pfg::BM - 1) / pfg::BM * nt128;
    }
    if (tot128 <= 0 || tot128 > 0x7FFFFFFFLL) return false;
    // Wave 4E-7 (universal, bit-exact): NT output store preserves 48 MiB dq_gu/dq_d weights in 64 MiB MALL (-3.2% grouped GEMM).
    const bool nt_y = (parse_env_int("STRATA_PF_GEMM_NT_Y", 1) > 0);
    // Wave 4F-A (universal, bit-exact): 2-WG/CU 64x128x64 cuts MoE M-padding & tail-wave idle (1.08x-1.31x).
    const bool grp64_on = (parse_env_int("STRATA_PF_DQ_GRP64", 1) > 0);
    const int64_t avg_m = sum_m / d.n_tasks;
    (void) max_m;
    const bool use_grp64 = grp64_on && (d.N < 256 || tot128 <= 240 || avg_m < 640);
    if (use_grp64) {
        const int nt64 = (d.N + 127) / 128;
        int64_t tot64 = 0;
        for (int i = 0; i < d.n_tasks; ++i) {
            auto& tk = d.t[i];
            const int64_t tc = ((int64_t) tk.M + 63) / 64 * nt64;
            if (tc <= 0 || tot64 + tc > 0x7FFFFFFFLL) return false;
            tk.tile_start = (int) tot64;
            tk.tile_count = (int) tc;
            tot64 += tc;
        }
        if (nt_y) pfg::kernel_bk64_grouped_64x128<true><<<(unsigned) tot64, 256, 0, static_cast<hipStream_t>(stream)>>>(d);
        else      pfg::kernel_bk64_grouped_64x128<false><<<(unsigned) tot64, 256, 0, static_cast<hipStream_t>(stream)>>>(d);
        return hipGetLastError() == hipSuccess;
    }
    int64_t tot = 0;
    for (int i = 0; i < d.n_tasks; ++i) {
        auto& tk = d.t[i];
        const int64_t tc = ((int64_t) tk.M + pfg::BM - 1) / pfg::BM * nt128;
        if (tc <= 0 || tot + tc > 0x7FFFFFFFLL) return false;
        tk.tile_start = (int) tot;
        tk.tile_count = (int) tc;
        tot += tc;
    }
    if (nt_y) pfg::kernel_bk64_grouped<true><<<(unsigned) tot, 256, 0, static_cast<hipStream_t>(stream)>>>(d);
    else      pfg::kernel_bk64_grouped<false><<<(unsigned) tot, 256, 0, static_cast<hipStream_t>(stream)>>>(d);
    return hipGetLastError() == hipSuccess;
}

#if defined(__HIP_PLATFORM_AMD__)
bool strata_pf_fuse_qkvz_enabled() {
    return parse_env_int("STRATA_PF_FUSE_QKVZ", 0) > 0;
}

bool strata_pf_gemm_f16_dual_n_ld(const uint16_t* X, int64_t ldx,
                                  const uint16_t* W0, int64_t ldw0, float* Y0, int64_t N0, int64_t ldy0,
                                  const uint16_t* W1, int64_t ldw1, float* Y1, int64_t N1, int64_t ldy1,
                                  int64_t T, int64_t K, float beta, void* stream) {
    if (!X || !W0 || !Y0 || !W1 || !Y1 || T < 64 || N0 < 256 || N1 < 256 || K < 64 || (K % 64) != 0)
        return false;
    if ((N0 % 256) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W0) | reinterpret_cast<uintptr_t>(W1)) & 15u) != 0u)
        return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy0 <= 0) ldy0 = N0;
    if (ldy1 <= 0) ldy1 = N1;
    if (ldx < K || ldw0 < K || ldw1 < K || (ldx % 8) != 0 || (ldw0 % 8) != 0 || (ldw1 % 8) != 0) return false;
    if (ldx > (1LL << 30) || ldw0 > (1LL << 30) || ldw1 > (1LL << 30) ||
        ldy0 < N0 || ldy1 < N1 || ldy0 > (1LL << 30) || ldy1 > (1LL << 30) ||
        T > (1LL << 30) || N0 > (1LL << 30) || N1 > (1LL << 30) || (N0 + N1) > (1LL << 30) || K > (1LL << 30))
        return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    const int64_t grid64 = mt * ((N0 + N1 + 255) / 256);
    if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
    const unsigned grid = (unsigned) grid64;
    const int acc = beta == 1.0f ? 1 : 0;
    const bool setprio = rdna3_wmma_swizzle_mode() >= 2;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (setprio) {
        pfg::kernel_bk64_dual_n<true><<<grid, 256, 0, s>>>(
            (const _Float16*) X, (int) ldx,
            (const _Float16*) W0, (int) ldw0, Y0, (int) N0, (int) ldy0,
            (const _Float16*) W1, (int) ldw1, Y1, (int) N1, (int) ldy1,
            (int) T, (int) K, acc);
    } else {
        pfg::kernel_bk64_dual_n<false><<<grid, 256, 0, s>>>(
            (const _Float16*) X, (int) ldx,
            (const _Float16*) W0, (int) ldw0, Y0, (int) N0, (int) ldy0,
            (const _Float16*) W1, (int) ldw1, Y1, (int) N1, (int) ldy1,
            (int) T, (int) K, acc);
    }
    return hipGetLastError() == hipSuccess;
}
#endif

bool strata_pf_gdn_ab_wmma_launch(const uint16_t* X, const uint16_t* A, const uint16_t* B,
                                  float* Y, int64_t T, void* stream) {
    if (!X || !A || !B || !Y || T <= 0 || T > (1 << 20)) return false;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B)) & 15u) != 0u) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const unsigned grid = (unsigned) ((T + pfg::BM - 1) / pfg::BM);
    pfg::kernel_gdn_ab_wmma<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(X, A, B, Y, (int) T);
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_gemm_bf16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                            int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    const char* env = std::getenv("STRATA_PF_BF16_WMMA");
    if (env && env[0] == '0') return false;
    if (!X || !W || !Y || T <= 0 || K < 64 || (K % 64) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(W)) & 15u) != 0u) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    if (ldw <= 0) ldw = K;
    if (ldx < K || ldw < K || (ldx % 8) != 0 || (ldw % 8) != 0 || ldx > (1LL << 30) || ldw > (1LL << 30)) return false;
    if (ldy < N || ldy > (1LL << 30) || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int acc = beta == 1.0f ? 1 : 0;
    if (N == 1) {
        const char* n1_env = std::getenv("STRATA_PF_BF16_N1");
        if (n1_env && n1_env[0] == '0') return false;
        if ((K % 256) != 0 || K > 16384) return false;
        const int64_t grid_n1 = (T + 7) / 8;
        if (grid_n1 <= 0 || grid_n1 > 0x7FFFFFFFLL) return false;
        const size_t lds_bytes = (size_t) K * sizeof(uint16_t);
        pfg::kernel_bf16_n1<<<(unsigned) grid_n1, 256, lds_bytes, s>>>(
            X, W, Y, (int) T, (int) K, (int) ldx, (int) ldy, acc);
        return hipGetLastError() == hipSuccess;
    }
    if (T < 64 || N < 64) return false;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    if (N >= 1024) {
        const int64_t grid64 = mt * ((N + 255) / 256);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        pfg::kernel_bf16_bk64<256, 64, 1><<<(unsigned) grid64, 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
    } else if (N >= 128) {
        const int64_t grid64 = mt * ((N + 127) / 128);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        pfg::kernel_bf16_bk64<128, 32, 1><<<(unsigned) grid64, 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
    } else {
        const int64_t grid64 = mt * ((N + 63) / 64);
        if (grid64 <= 0 || grid64 > 0x7FFFFFFFLL) return false;
        pfg::kernel_bf16_bk64<64, 16, 2><<<(unsigned) grid64, 256, 0, s>>>(
            X, W, Y, (int) T, (int) N, (int) K, (int) ldy, acc, (int) ldx, (int) ldw);
    }
    return hipGetLastError() == hipSuccess;
}

#else
// Non-GFX11 compilation fallback (forwards to RDNA4 gfx12 Wave32 WMMA when built with HIP)
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, ldx, W, ldw, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) ldx; (void) W; (void) ldw; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_pf_gemm_f16_grouped(const StrataPfGemmGroupedDesc&, void*) {
    return false;
}
#if defined(__HIP_PLATFORM_AMD__)
bool strata_pf_fuse_qkvz_enabled() {
    return false;
}
bool strata_pf_gemm_f16_dual_n_ld(const uint16_t*, int64_t,
                                  const uint16_t*, int64_t, float*, int64_t, int64_t,
                                  const uint16_t*, int64_t, float*, int64_t, int64_t,
                                  int64_t, int64_t, float, void*) {
    return false;
}
#endif
bool strata_pf_gemm_bf16_ld(const uint16_t*, int64_t, const uint16_t*, int64_t, float*, int64_t,
                            int64_t, int64_t, int64_t, float, void*) {
    return false;
}
bool strata_pf_padded_gemm_available() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_wmma_device_available();
#else
    return false;
#endif
}
bool strata_pf_gdn_ab_bf16(const uint16_t*, const uint16_t*, const uint16_t*, float*, int64_t, void*) {
    return false;
}
bool strata_pf_inject4_bf16(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                           int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_hcdown_silu_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, uint16_t*,
                                float*, int64_t, int64_t, float, bool, void*) {
    return false;
}
bool strata_pf_hcdown_exact_bf16(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
#endif
