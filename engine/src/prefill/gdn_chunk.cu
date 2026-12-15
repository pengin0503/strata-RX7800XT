// src/prefill/gdn_chunk.cu - see include/strata/prefill/gdn_chunk.hpp for the math and the contract.
//
// Three kernels, the same three stages as llama.cpp-v100's gdn-chunk-sm70 (cumsum / kkt / fwd), hand-written
// plain CUDA/HIP - FP32 throughout, no FP16 staging and no tensor cores yet.  What the chunking buys is the
// shape of the serial chain: T tokens become T/64 chunk steps, each step a batch of dense matmuls over 64
// tokens instead of one token's rank-1 update behind two __syncthreads.
//
// Per CTA: one (v head, 32-column slice) of the state, all chunks in order (the state slice lives in
// registers - the chunk-serial scan of the reference's fwd kernel).  The per-chunk 64x64 matrices A and P are
// computed once per (chunk, head) by the kkt kernel and read by the four column slices.
#include "strata/prefill/gdn_chunk.hpp"

#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include <cuda_fp16.h>
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"
#include "strata/core/pin_budget.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/kv_mall_hint.hpp"

#include "strata/core/hip_wave32_primitives.cuh"

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size,
              HK = strata::core::kCompiledGeometry.ssm_k_heads,
              HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int CH = 64;                               // tokens per chunk
constexpr int NS = 32;                               // value columns per fwd CTA
constexpr int NSE = S / NS;                          // 4 slices per head
constexpr int SEG = 32;                              // chunks per pipeline segment (sizes the workspace)
// Wave32 active mask & RDNA3 (gfx1101) 64 KiB LDS ceiling.
constexpr uint32_t kWarpFullMask = 0xFFFFFFFFu;
constexpr int kWarpSize = 32;
constexpr int kGfx1101LdsMaxBytes = 65536;
// Numerical guard thresholds for WY chunk recurrence (bit-exact ΔKLD=0 for all normal finite inputs).
constexpr float kSubnormalFlushThresh = 1.17549435e-38f;  // FLT_MIN
constexpr float kSafeExpMin = -80.0f;
constexpr float kSafeExpMax = 20.0f;

#if !defined(__HIPCC__)
// the wmma kernel's dynamic shared memory: 84 KB (opt-in on Volta sm_70)
constexpr int WMMA_SMEM = (2 * CH * S + S * NS) * (int) sizeof(__half) + S * NS * (int) sizeof(float) +
                          2 * CH * CH * (int) sizeof(__half) + CH * NS * (int) sizeof(float) +
                          CH * NS * (int) sizeof(__half);
#endif

__device__ __forceinline__ float gdn_sanitize_finite(float x) {
    if (!isfinite(x)) return 0.0f;
    return (fabsf(x) < kSubnormalFlushThresh) ? 0.0f : x;
}

__device__ __forceinline__ float gdn_safe_exp(float x) {
    if (!isfinite(x)) return 0.0f;
    const float clamped = fminf(fmaxf(x, kSafeExpMin), kSafeExpMax);
    const float e = expf(clamped);
    return (e < kSubnormalFlushThresh) ? 0.0f : e;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_chunk %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// Wave32 intra-wave inclusive scan: register-only DPP row_shr + readlane(15) on RDNA3/4 (gfx11/gfx12),
// with bit-exact __shfl_up_sync fallback on CUDA (sm_86) and other targets.
__device__ __forceinline__ float gdn_wave32_inclusive_scan(float val, int lane) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32 &&     (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    // bound_ctrl=true zeroes OOB lanes (row_lane < d), enabling 4 branchless single-cycle DPP adds.
    val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x111, 0xF, 0xF, true));
    val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x112, 0xF, 0xF, true));
    val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x114, 0xF, 0xF, true));
    val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x118, 0xF, 0xF, true));
    const float half_carry = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(val), 15));
    if (lane >= 16) val += half_carry;
    return val;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const float u = __shfl_up(val, off, kWarpSize);
        if (lane >= off) val += u;
    }
    return val;
#else
#pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const float u = __shfl_up_sync(kWarpFullMask, val, off, kWarpSize);
        if (lane >= off) val += u;
    }
    return val;
#endif
}

// g_cumsum[lt * HV + h] = inclusive cumsum of gate over the segment's tokens (lt = segment-local token).
// One block of 64 (2 Wave32 waves): intra-wave inclusive scan + single LDS barrier cross-wave carry
// (reduces 12 barriers of LDS Kogge-Stone to 1 barrier on RX 7800 XT gfx1101).
#if defined(__HIPCC__)
__global__ void __launch_bounds__(CH, 8) gdn_chunk_cumsum_kernel(
#else
__global__ void __launch_bounds__(CH, 4) gdn_chunk_cumsum_kernel(
#endif
                                                                 float* __restrict__ gcum,
                                                                 const float* __restrict__ gate, int ntok) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int wave = tid >> 5;
    const int lt = blockIdx.x * CH + tid;
    const float raw = lt < ntok ? __ldg(gate + (size_t) lt * HV + h) : 0.0f;
    float val = gdn_wave32_inclusive_scan(gdn_sanitize_finite(raw), lane);
    __shared__ float wave0_total;
    if (tid == kWarpSize - 1) wave0_total = val;
    STRATA_HIP_LDS_BARRIER();
    if (wave == 1) val += wave0_total;
    if (lt < ntok) gcum[(size_t) lt * HV + h] = gdn_sanitize_finite(val);
}

// Per (chunk, head): the decayed Gram matrices the fwd kernel's solve and output sum read,
//   A[t][s] = beta_t exp(c_t - c_s) (k_t . k_s)  for s < t   (the (I + strict_lower) solve matrix)
//   P[t][s] = exp(c_t - c_s) (q_t . k_s)          for s <= t  (the output sum)
#if defined(__HIPCC__)
// RDNA 3 (gfx1101) has a 64 KiB (65,536 B) LDS ceiling: SP = S (128) keeps 2 * 64 * 128 * 4 == 65,536 B exact,
// and 16-byte-aligned 4-float XOR bank swizzle (col ^ ((row << 2) & 28)) preserves float4 alignment for
// ds_write_b128/ds_read_b128 while eliminating 32-bank conflicts across all 8 quarter-wave lanes.
constexpr int kKktSp = S;
constexpr int kKktSwizzleMask = (((S & -S) >= 32) ? 31 : ((S & -S) - 1)) & ~3;
static_assert(S % 4 == 0 && C % 4 == 0 && NS % 4 == 0, "gdn_chunk float4 staging requires S, C, NS divisible by 4");
__device__ __forceinline__ int kkt_swizzle(int row, int col) { return col ^ ((row << 2) & kKktSwizzleMask); }
#else
constexpr int kKktSp = S + 1;
__device__ __forceinline__ int kkt_swizzle(int /*row*/, int col) { return col; }
#endif
constexpr int kKktSmemBytes = 2 * CH * kKktSp * (int) sizeof(float);
#if defined(__HIPCC__)
static_assert(kKktSmemBytes <= kGfx1101LdsMaxBytes, "gdn_chunk_kkt_kernel LDS exceeds gfx1101 64 KiB/CU limit");
#endif

// Deduplicated 4-way unrolled swizzled dot-product over S elements (exact even/odd FMA parity).
__device__ __forceinline__ float kkt_dot_swizzled(const float* __restrict__ a, int row_a,
                                                  const float* __restrict__ b, int row_b) {
    float p0 = 0.0f, p1 = 0.0f;
    const int base_a = row_a * kKktSp;
    const int base_b = row_b * kKktSp;
#pragma unroll 4
    for (int i = 0; i < S; i += 4) {
#if defined(__HIPCC__)
        const float4 a4 = *reinterpret_cast<const float4*>(&a[base_a + kkt_swizzle(row_a, i)]);
        const float4 b4 = *reinterpret_cast<const float4*>(&b[base_b + kkt_swizzle(row_b, i)]);
        p0 = fmaf(a4.x, b4.x, p0);
        p1 = fmaf(a4.y, b4.y, p1);
        p0 = fmaf(a4.z, b4.z, p0);
        p1 = fmaf(a4.w, b4.w, p1);
#else
        const float a0 = a[base_a + kkt_swizzle(row_a, i + 0)];
        const float b0 = b[base_b + kkt_swizzle(row_b, i + 0)];
        const float a1 = a[base_a + kkt_swizzle(row_a, i + 1)];
        const float b1 = b[base_b + kkt_swizzle(row_b, i + 1)];
        const float a2 = a[base_a + kkt_swizzle(row_a, i + 2)];
        const float b2 = b[base_b + kkt_swizzle(row_b, i + 2)];
        const float a3 = a[base_a + kkt_swizzle(row_a, i + 3)];
        const float b3 = b[base_b + kkt_swizzle(row_b, i + 3)];
        p0 = fmaf(a0, b0, p0);
        p1 = fmaf(a1, b1, p1);
        p0 = fmaf(a2, b2, p0);
        p1 = fmaf(a3, b3, p1);
#endif
    }
    return p0 + p1;
}

// Fused (qs[t] . ks[s], ks[t] . ks[s]) dot-product: reuses ks[s] LDS loads once instead of twice (bit-exact FMA parity).
__device__ __forceinline__ void kkt_dot_qk_kk_swizzled(const float* __restrict__ qs, const float* __restrict__ ks,
                                                       int row_t, int row_s, float& qk_out, float& kk_out) {
    float qp0 = 0.0f, qp1 = 0.0f, kp0 = 0.0f, kp1 = 0.0f;
    const int base_t = row_t * kKktSp;
    const int base_s = row_s * kKktSp;
#pragma unroll 4
    for (int i = 0; i < S; i += 4) {
#if defined(__HIPCC__)
        const int off_t = base_t + kkt_swizzle(row_t, i);
        const float4 qt4 = *reinterpret_cast<const float4*>(&qs[off_t]);
        const float4 kt4 = *reinterpret_cast<const float4*>(&ks[off_t]);
        const float4 ks4 = *reinterpret_cast<const float4*>(&ks[base_s + kkt_swizzle(row_s, i)]);
        qp0 = fmaf(qt4.x, ks4.x, qp0);
        qp1 = fmaf(qt4.y, ks4.y, qp1);
        qp0 = fmaf(qt4.z, ks4.z, qp0);
        qp1 = fmaf(qt4.w, ks4.w, qp1);
        kp0 = fmaf(kt4.x, ks4.x, kp0);
        kp1 = fmaf(kt4.y, ks4.y, kp1);
        kp0 = fmaf(kt4.z, ks4.z, kp0);
        kp1 = fmaf(kt4.w, ks4.w, kp1);
#else
        const float ks0 = ks[base_s + kkt_swizzle(row_s, i + 0)];
        const float ks1 = ks[base_s + kkt_swizzle(row_s, i + 1)];
        const float ks2 = ks[base_s + kkt_swizzle(row_s, i + 2)];
        const float ks3 = ks[base_s + kkt_swizzle(row_s, i + 3)];
        qp0 = fmaf(qs[base_t + kkt_swizzle(row_t, i + 0)], ks0, qp0);
        qp1 = fmaf(qs[base_t + kkt_swizzle(row_t, i + 1)], ks1, qp1);
        qp0 = fmaf(qs[base_t + kkt_swizzle(row_t, i + 2)], ks2, qp0);
        qp1 = fmaf(qs[base_t + kkt_swizzle(row_t, i + 3)], ks3, qp1);
        kp0 = fmaf(ks[base_t + kkt_swizzle(row_t, i + 0)], ks0, kp0);
        kp1 = fmaf(ks[base_t + kkt_swizzle(row_t, i + 1)], ks1, kp1);
        kp0 = fmaf(ks[base_t + kkt_swizzle(row_t, i + 2)], ks2, kp0);
        kp1 = fmaf(ks[base_t + kkt_swizzle(row_t, i + 3)], ks3, kp1);
#endif
    }
    qk_out = qp0 + qp1;
    kk_out = kp0 + kp1;
}

#if defined(__HIPCC__)
// 64 KiB LDS limits gfx1101 to 1 WG/CU; 256 threads (8 Wave32 waves = 2 waves/SIMD) doubles occupancy vs 128 threads.
constexpr int kKktThreads = 256;
constexpr int kKktMinBlocks = 1;
#else
constexpr int kKktThreads = 128;
constexpr int kKktMinBlocks = 2;
#endif

template <bool NT_STREAM = false>
__global__ void __launch_bounds__(kKktThreads, kKktMinBlocks) gdn_chunk_kkt_kernel(
                                                               float* __restrict__ A, float* __restrict__ P,
                                                               const float* __restrict__ h,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ gcum, int nchunks) {
    (void) nchunks;
    constexpr int SP = kKktSp;
    extern __shared__ __align__(16) float sh[];
    float* ks = sh;
    float* qs = sh + CH * SP;
    const int hh = blockIdx.y, ch = blockIdx.x, qh = STRATA_GDN_QH(hh, HK, HV);
    const int64_t base = (size_t) ch * CH;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    // Vectorized float4 staging from global/MALL into bank-swizzled LDS.
    for (int i4 = threadIdx.x; i4 < CH * (S / 4); i4 += blockDim.x) {
        const int t = i4 / (S / 4), j = (i4 % (S / 4)) * 4;
        const float4 kv = strata::kernels::kv_load_f4<NT_STREAM>(reinterpret_cast<const float4*>(kh + (size_t) t * C + j));
        const float4 qv = strata::kernels::kv_load_f4<NT_STREAM>(reinterpret_cast<const float4*>(qh_ + (size_t) t * C + j));
#if defined(__HIPCC__)
        const int off = t * SP + kkt_swizzle(t, j);
        *reinterpret_cast<float4*>(&ks[off]) = kv;
        *reinterpret_cast<float4*>(&qs[off]) = qv;
#else
        ks[t * SP + kkt_swizzle(t, j + 0)] = kv.x;
        ks[t * SP + kkt_swizzle(t, j + 1)] = kv.y;
        ks[t * SP + kkt_swizzle(t, j + 2)] = kv.z;
        ks[t * SP + kkt_swizzle(t, j + 3)] = kv.w;
        qs[t * SP + kkt_swizzle(t, j + 0)] = qv.x;
        qs[t * SP + kkt_swizzle(t, j + 1)] = qv.y;
        qs[t * SP + kkt_swizzle(t, j + 2)] = qv.z;
        qs[t * SP + kkt_swizzle(t, j + 3)] = qv.w;
#endif
    }
    STRATA_HIP_LDS_BARRIER();
    float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    // Folded-rectangle bijection over CH*(CH/2)=2048 lower-triangular pairs + 32 diagonal entries:
    // eliminates 50% idle masked-off lanes while preserving bit-exact dot-product FMA order.
    static_assert((CH & 1) == 0, "gdn_chunk_kkt_kernel folded triangular mapping requires even CH");
    for (int p = threadIdx.x; p < CH * (CH / 2); p += blockDim.x) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
        const float dec = gdn_safe_exp(__ldg(gcum + (base + t) * HV + hh) - __ldg(gcum + (base + s) * HV + hh));
        if (s < t) {
            float qk_dot = 0.0f, kk_dot = 0.0f;
            kkt_dot_qk_kk_swizzled(qs, ks, t, s, qk_dot, kk_dot);
            Pp[t * CH + s] = gdn_sanitize_finite(qk_dot * dec);
            Ap[t * CH + s] = gdn_sanitize_finite(kk_dot * dec * __ldg(beta + (base + t) * HV + hh));
        } else {
            Pp[t * CH + s] = gdn_sanitize_finite(kkt_dot_swizzled(qs, t, ks, s) * dec);
        }
    }
    if (threadIdx.x < (CH / 2)) {
        const int t = (CH / 2) + threadIdx.x;
        const float g = __ldg(gcum + (base + t) * HV + hh);
        const float dec = isfinite(g) ? 1.0f : 0.0f;
        Pp[t * CH + t] = gdn_sanitize_finite(kkt_dot_swizzled(qs, t, ks, t) * dec);
    }
}

// Deduplicated 4-warp partial reduction & triangular WY FMA chain helpers for gdn_chunk_fwd_kernel.
__device__ __forceinline__ float sum4_partials(const float (&red)[2][2][4][NS], int parity, int slot, int c) {
    return (red[parity][slot][0][c] + red[parity][slot][1][c]) +
           (red[parity][slot][2][c] + red[parity][slot][3][c]);
}

__device__ __forceinline__ float wy_tri_fma(const float (&M)[CH][CH], const float (&dlt)[CH][NS],
                                            int t, int c, float init, float sign) {
    float acc0 = init, acc1 = 0.0f;
    int s = 0;
#pragma unroll 1
    for (; s + 4 <= t; s += 4) {
        // M is 16-byte aligned with CH == 64 (multiple of 4): 1 float4 LDS load replaces 4 scalar reads (bit-exact order).
        const float4 m4 = *reinterpret_cast<const float4*>(&M[t][s]);
        acc0 = fmaf(sign * m4.x, dlt[s + 0][c], acc0);
        acc1 = fmaf(sign * m4.y, dlt[s + 1][c], acc1);
        acc0 = fmaf(sign * m4.z, dlt[s + 2][c], acc0);
        acc1 = fmaf(sign * m4.w, dlt[s + 3][c], acc1);
    }
    for (; s < t; s += 2) {
        acc0 = fmaf(sign * M[t][s], dlt[s][c], acc0);
        if (s + 1 < t) acc1 = fmaf(sign * M[t][s + 1], dlt[s + 1][c], acc1);
    }
    return acc0 + acc1;
}

// The chunk-serial scan: one CTA per (v head, 32-column slice), state in registers, all chunks in order.
template <bool NT_STREAM = false>
#if defined(__HIPCC__)
// 43.5 KiB LDS limits gfx1101 to 1 WG/CU; minBlocks=1 avoids needless VGPR spilling on W[32].
__global__ void __launch_bounds__(128, 1) gdn_chunk_fwd_kernel(
#else
__global__ void __launch_bounds__(128, 2) gdn_chunk_fwd_kernel(
#endif
                                                               float* __restrict__ state, float* __restrict__ oc,
                                                               const float* __restrict__ h,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ gcum,
                                                               const float* __restrict__ A,
                                                               const float* __restrict__ P, int nchunks) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & (kWarpSize - 1), col = j0 + c;
    // red is double-buffered by token parity (one barrier per token, no reader/writer race)
    __shared__ __align__(16) float red[2][2][4][NS], dlt[CH][NS], As[CH][CH], Ps[CH][CH], ex[CH][2];
    static_assert(sizeof(red) + sizeof(dlt) + sizeof(As) + sizeof(Ps) + sizeof(ex) <= (size_t) kGfx1101LdsMaxBytes,
                  "gdn_chunk_fwd_kernel LDS exceeds gfx1101 64 KiB/CU limit");
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = __ldg(state + ((size_t) (w * NS + r) * HV + hh) * S + col);
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = __ldg(gcum + (base + CH - 1) * HV + hh);  // sigma: the chunk's total log-decay
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH * CH);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH * CH);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i4 = threadIdx.x; i4 < (CH * CH) / 4; i4 += blockDim.x) {
            As4[i4] = __ldg(Ap4 + i4);
            Ps4[i4] = __ldg(Pp4 + i4);
        }
        if (threadIdx.x < CH) {
            const float gc = __ldg(gcum + (base + threadIdx.x) * HV + hh);
            ex[threadIdx.x][0] = gdn_safe_exp(gc);
            ex[threadIdx.x][1] = gdn_safe_exp(sg - gc);
        }
        STRATA_HIP_LDS_BARRIER();
        const float sg_exp = ex[CH - 1][0];  // exp(sigma)
        for (int t = 0; t < CH; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float4* qt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + w * NS);
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < NS / 4; ++r4) {
                const float4 kv = strata::kernels::kv_load_f4<NT_STREAM>(kt4 + r4);
                const float4 qv = strata::kernels::kv_load_f4<NT_STREAM>(qt4 + r4);
                const int r = r4 * 4;
                up = fmaf(kv.x, W[r + 0], up);
                up1 = fmaf(kv.y, W[r + 1], up1);
                up = fmaf(kv.z, W[r + 2], up);
                up1 = fmaf(kv.w, W[r + 3], up1);
                qp = fmaf(qv.x, W[r + 0], qp);
                qp1 = fmaf(qv.y, W[r + 1], qp1);
                qp = fmaf(qv.z, W[r + 2], qp);
                qp1 = fmaf(qv.w, W[r + 3], qp1);
            }
            const int par = t & 1;
            red[par][0][w][c] = up + up1;
            red[par][1][w][c] = qp + qp1;
            STRATA_HIP_LDS_BARRIER();
            if (w == 0) {
                const float u_t = sum4_partials(red, par, 0, c);
                const float qW_t = sum4_partials(red, par, 1, c);
                const float b = __ldg(beta + (base + t) * HV + hh);
                const float v_t = __ldg(h + (base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col);
                // delta_t = beta_t (v_t - exp(c_t) u_t) - sum_{s<t} A[t][s] delta_s
                const float d = gdn_sanitize_finite(
                    wy_tri_fma(As, dlt, t, c, b * (v_t - ex[t][0] * u_t), -1.0f));
                dlt[t][c] = d;
                // Row t of As is dead after wy_tri_fma; stash qW_t there (0 extra LDS) so all 4 warps compute oc in parallel.
#if defined(__HIPCC__)
                asm volatile("" ::: "memory");
#else
                __syncwarp(kWarpFullMask);
#endif
                As[t][c] = qW_t;
            }
        }
        STRATA_HIP_LDS_BARRIER();  // all dlt rows and stashed qW_t values are visible
        for (int t = w; t < CH; t += 4) {
            const float o = wy_tri_fma(Ps, dlt, t, c, ex[t][0] * As[t][c] + Ps[t][t] * dlt[t][c], 1.0f);
            oc[((base + t) * HV + hh) * S + col] = gdn_sanitize_finite(o * rsqrt_S);
        }
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + s) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r4 = 0; r4 < NS / 4; ++r4) {
                const float4 kv = strata::kernels::kv_load_f4<NT_STREAM>(kt4 + r4);
                const int r = r4 * 4;
                W[r + 0] = fmaf(kv.x, ds, W[r + 0]);
                W[r + 1] = fmaf(kv.y, ds, W[r + 1]);
                W[r + 2] = fmaf(kv.z, ds, W[r + 2]);
                W[r + 3] = fmaf(kv.w, ds, W[r + 3]);
            }
        }
        if (ch + 1 < nchunks) STRATA_HIP_LDS_BARRIER();
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = gdn_sanitize_finite(W[r]);
}

// ---------------------------------------------------------------- wmma (m16n16k16) variant (CUDA Volta sm_70)
#if !defined(__HIPCC__)

__global__ void __launch_bounds__(128) gdn_chunk_wmma_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                             const float* __restrict__ h,
                                                             const float* __restrict__ beta,
                                                             const float* __restrict__ gcum, int nchunks) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
    namespace wmma = ::nvcuda::wmma;
    extern __shared__ __align__(1024) unsigned char smem[];
    __half* Ks = (__half*) smem;                                   // [CH][S]
    __half* Qs = Ks + CH * S;                                      // [CH][S]
    __half* W16 = Qs + CH * S;                                     // [S][NS]
    float* Ug = (float*) (W16 + S * NS);                           // [S][NS] f32
    __half* As = (__half*) (Ug + S * NS);                          // [CH][CH]
    __half* Ps = As + CH * CH;                                     // [CH][CH]
    float* dlt = (float*) (Ps + CH * CH);                          // [CH][NS]
    __half* dlt16 = (__half*) (dlt + CH * NS);                     // [CH][NS]

    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = STRATA_GDN_QH(hh, HK, HV);
    const int w = threadIdx.x >> 5, c = threadIdx.x & 31, col = j0 + c;
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        Ug[i] = state[(size_t) r * HV * S + (size_t) hh * S + j0 + j];
        W16[i] = __float2half_rn(Ug[i]);
    }
    STRATA_HIP_LDS_BARRIER();
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> wF[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::load_matrix_sync(wF[mi][nj], Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, NS,
                                   wmma::mem_row_major);
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];
        for (int i4 = threadIdx.x; i4 < CH * S / 4; i4 += blockDim.x) {
            const int t = (i4 * 4) / S, j4 = (i4 * 4) % S;
            const float4 k4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + j4);
            const float4 q4 = *reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + j4);
            Ks[t * S + j4 + 0] = __float2half_rn(k4.x);
            Ks[t * S + j4 + 1] = __float2half_rn(k4.y);
            Ks[t * S + j4 + 2] = __float2half_rn(k4.z);
            Ks[t * S + j4 + 3] = __float2half_rn(k4.w);
            Qs[t * S + j4 + 0] = __float2half_rn(q4.x);
            Qs[t * S + j4 + 1] = __float2half_rn(q4.y);
            Qs[t * S + j4 + 2] = __float2half_rn(q4.z);
            Qs[t * S + j4 + 3] = __float2half_rn(q4.w);
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                        wmma::mem_row_major);
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < S * NS; i += blockDim.x) W16[i] = __float2half_rn(Ug[i]);
        STRATA_HIP_LDS_BARRIER();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> bF;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> gF[4];
            for (int pass = 0; pass < 2; ++pass) {
#pragma unroll
                for (int nj = 0; nj < 4; ++nj) wmma::fill_fragment(gF[nj], 0.0f);
                for (int kk = 0; kk < S / 16; ++kk) {
                    wmma::load_matrix_sync(aF, (pass ? Qs : Ks) + (size_t) (w * 16) * S + kk * 16, S);
                    for (int nj = 0; nj < 4; ++nj) {
                        wmma::load_matrix_sync(bF, Ks + kk * 16 + (size_t) (16 * nj) * S, S);
                        wmma::mma_sync(gF[nj], aF, bF, gF[nj]);
                    }
                }
                for (int nj = 0; nj < 4; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 16) * CH + 16 * nj, gF[nj], CH, wmma::mem_row_major);
                STRATA_HIP_LDS_BARRIER();
                for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
                    const int t = p / CH, s = p % CH;
                    const float dec = gdn_safe_exp(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    if (pass)
                        Ps[t * CH + s] = s <= t ? __float2half_rn(Ug[t * CH + s] * dec) : __float2half_rn(0.0f);
                    else if (s < t)
                        As[t * CH + s] = __float2half_rn(Ug[t * CH + s] * dec * beta[(base + t) * HV + hh]);
                }
                STRATA_HIP_LDS_BARRIER();
            }
        }
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> uF[2][2];
            const __half* src = w < 2 ? Ks : Qs;
            const int row0 = (w & 1) * 32;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(uF[mi][nj], 0.0f);
            for (int kk = 0; kk < S / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], W16 + kk * 16 * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, src + (size_t) (row0 + 16 * mi) * S + kk * 16, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(uF[mi][nj], aF, bF[nj], uF[mi][nj]);
                }
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
#pragma unroll
                for (int nj = 0; nj < 2; ++nj)
                    wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, uF[mi][nj], NS,
                                            wmma::mem_row_major);
            STRATA_HIP_LDS_BARRIER();
        }
        for (int t = 0; t < CH; ++t) {
            if (w == 0) {
                const float gc = gcum[(base + t) * HV + hh];
                const float ex0 = gdn_safe_exp(gc);
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                float d[8];
                d[0] = b * (v_t - ex0 * Ug[t * NS + c]);
#pragma unroll
                for (int q = 1; q < 8; ++q) d[q] = 0.0f;
                int s0 = 0;
#pragma unroll 1
                for (; s0 + 8 <= t; s0 += 8) {
#pragma unroll
                    for (int q = 0; q < 8; ++q)
                        d[q] = fmaf(-__half2float(As[t * CH + s0 + q]), dlt[(s0 + q) * NS + c], d[q]);
                }
#pragma unroll 1
                for (; s0 < t; ++s0) d[0] = fmaf(-__half2float(As[t * CH + s0]), dlt[s0 * NS + c], d[0]);
                dlt[t * NS + c] = gdn_sanitize_finite((d[0] + d[1] + d[2] + d[3]) + (d[4] + d[5] + d[6] + d[7]));
            }
        }
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) dlt16[i] = __float2half_rn(dlt[i]);
        STRATA_HIP_LDS_BARRIER();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> oF[2];
            for (int nj = 0; nj < 2; ++nj) wmma::fill_fragment(oF[nj], 0.0f);
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
                wmma::load_matrix_sync(aF, Ps + (size_t) (w * 16) * CH + kk * 16, CH);
                for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(oF[nj], aF, bF[nj], oF[nj]);
            }
            for (int nj = 0; nj < 2; ++nj)
                wmma::store_matrix_sync(Ug + S * NS + (size_t) (w * 16) * NS + 16 * nj, oF[nj], NS,
                                        wmma::mem_row_major);
        }
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int t = i / NS;
            oc[((base + t) * HV + hh) * S + j0 + (i % NS)] = gdn_sanitize_finite(
                (Ug[S * NS + i] + gdn_safe_exp(gcum[(base + t) * HV + hh]) * Ug[(64 + t) * NS + (i % NS)]) * rsqrt_S);
        }
        STRATA_HIP_LDS_BARRIER();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int s = i / NS;
            dlt16[i] = __float2half_rn(__half2float(dlt16[i]) * gdn_safe_exp(sg - gcum[(base + s) * HV + hh]));
        }
        const float sg_exp = gdn_safe_exp(sg);
        STRATA_HIP_LDS_BARRIER();
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nj = 0; nj < 2; ++nj)
#pragma unroll
                for (int q = 0; q < 8; ++q) wF[mi][nj].x[q] *= sg_exp;
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> aF;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bF[2];
            for (int kk = 0; kk < CH / 16; ++kk) {
                for (int nj = 0; nj < 2; ++nj)
                    wmma::load_matrix_sync(bF[nj], dlt16 + (size_t) (kk * 16) * NS + 16 * nj, NS);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    wmma::load_matrix_sync(aF, Ks + (w * 32 + 16 * mi) + (size_t) (kk * 16) * S, S);
                    for (int nj = 0; nj < 2; ++nj) wmma::mma_sync(wF[mi][nj], aF, bF[nj], wF[mi][nj]);
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                    wmma::mem_row_major);
    STRATA_HIP_LDS_BARRIER();
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        state[(size_t) r * HV * S + (size_t) hh * S + j0 + j] = gdn_sanitize_finite(Ug[i]);
    }
#endif
}
#endif  // !HIPCC

// Lock-free env parsers using std::atomic + std::strtol (NEVER static const std::getenv or atoi(getenv)).
inline long gdn_parse_env_long(const char* v, long def) noexcept {
    if (v == nullptr || v[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE) return def;
    return parsed;
}

inline int gdn_env_int_cached(std::atomic<int>& slot, const char* name, int def) noexcept {
    int c = slot.load(std::memory_order_relaxed);
    if (c == INT_MIN) {
        const char* v = std::getenv(name);
        const long parsed = v != nullptr ? gdn_parse_env_long(v, (long) def) : (long) def;
        c = parsed > (long) INT_MAX ? INT_MAX : (parsed < (long) (INT_MIN + 1) ? (INT_MIN + 1) : (int) parsed);
        slot.store(c, std::memory_order_relaxed);
    }
    return c;
}

inline bool gdn_is_gfx1101(int dev) noexcept {
#if defined(__HIPCC__)
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    if (dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (v == 0) {
        hipDeviceProp_t p{};
        const bool ok = hipGetDeviceProperties(&p, dev) == hipSuccess;
        if (!ok) (void) hipGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) dev;
    return false;
#endif
}

// STRATA_GFX11_PREFILL_ROOFLINE: default ON on gfx1101 via lock-free std::atomic + std::strtol.
inline bool gdn_gfx11_prefill_roofline_enabled() noexcept {
    static std::atomic<int> env_cache{-2};   // -2 uninitialized, -1 unset, 0 off, 1 on
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        const char* v = std::getenv("STRATA_GFX11_PREFILL_ROOFLINE");
        env = (v != nullptr && v[0] != '\0') ? (gdn_parse_env_long(v, 1L) != 0L ? 1 : 0) : -1;
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return gdn_is_gfx1101(dev);
#else
    return false;
#endif
}

// Wave 1 reclaimable prefill scratch budget integration:
// Caps GDN chunk workspace strictly within the reclaimable prefill scratch tier so 16K/32K/128K
// prefill runs in O(1) bounded scratch segments and NEVER evicts decode-resident experts.
constexpr uint64_t kGdnReclaimableScratchDefaultBytes = 32ULL << 20;   // 32 MiB default ceiling (< 52 MiB MALL safe cap)
constexpr uint64_t kGdnReclaimableScratchMinBytes = 4ULL << 20;        // 4 MiB floor (>= 2 chunks)
constexpr uint64_t kGdnReclaimableScratchMaxBytes = strata::kernels::kUniversalKvMallSafeCapBytes;  // 52 MiB hard ceiling
constexpr int64_t kGdnLongPrefillStreamMinT = 16384;                   // 16K/32K/128K streaming threshold

inline uint64_t gdn_workspace_bytes_for_chunks(size_t chunks) noexcept {
    const uint64_t mat_bytes = 2ULL * static_cast<uint64_t>(chunks) * static_cast<uint64_t>(HV) *
                               static_cast<uint64_t>(CH) * static_cast<uint64_t>(CH) * sizeof(float);
    const uint64_t gcum_bytes = static_cast<uint64_t>(chunks) * static_cast<uint64_t>(CH) *
                                static_cast<uint64_t>(HV) * sizeof(float);
    return strata::kernels::saturating_add_u64(mat_bytes, gcum_bytes);
}

inline uint64_t gdn_reclaimable_scratch_budget_bytes() noexcept {
    static std::atomic<int> cap_mib_cache{INT_MIN};
    const int cap_mib = gdn_env_int_cached(cap_mib_cache, "STRATA_PREFILL_SCRATCH_CAP_MIB", 0);
    uint64_t budget = kGdnReclaimableScratchDefaultBytes;
    if (cap_mib > 0) {
        const uint64_t req = static_cast<uint64_t>(cap_mib) << 20;
        budget = std::clamp<uint64_t>(req, kGdnReclaimableScratchMinBytes, kGdnReclaimableScratchMaxBytes);
    }
    // Honor Wave 1 UnifiedMemoryBudget / HIP safe cap: never exceed 1/128th of the active VRAM safe cap.
    const uint64_t vram_cap = strata::core::pin_budget_unified_plan_active()
                                  ? strata::core::pin_budget_unified_vram_cap_bytes()
                                  : strata::core::pin_budget_hip_safe_cap_bytes();
    if (vram_cap > 0ull) {
        const uint64_t vram_share = std::max<uint64_t>(kGdnReclaimableScratchMinBytes, vram_cap / 128ull);
        budget = std::min<uint64_t>(budget, vram_share);
    }
    return std::clamp<uint64_t>(budget, kGdnReclaimableScratchMinBytes, kGdnReclaimableScratchMaxBytes);
}

inline size_t gdn_budget_max_chunks() noexcept {
    const uint64_t per_chunk = gdn_workspace_bytes_for_chunks(1u);
    if (per_chunk == 0ull) return (size_t) SEG;
    const uint64_t budget = gdn_reclaimable_scratch_budget_bytes();
    const size_t by_budget = static_cast<size_t>(budget / per_chunk);
    return std::clamp<size_t>(by_budget, 1u, static_cast<size_t>(SEG));
}

inline bool gdn_scratch_reclaim_after_prefill() noexcept {
    static std::atomic<int> reclaim_cache{INT_MIN};
    return gdn_env_int_cached(reclaim_cache, "STRATA_GDN_SCRATCH_RECLAIM", 0) != 0;
}

struct Ws {
    float* A = nullptr;      // [seg_cap][HV][CH][CH]
    float* P = nullptr;      // [seg_cap][HV][CH][CH]
    float* gcum = nullptr;   // [seg_cap*CH][HV]
    size_t cap = 0;          // in chunks (strictly <= gdn_budget_max_chunks())
    void release(cudaStream_t cs) {
        if (A || P || gcum) (void) cudaStreamSynchronize(cs);
        if (A) { cudaFree(A); A = nullptr; }
        if (P) { cudaFree(P); P = nullptr; }
        if (gcum) { cudaFree(gcum); gcum = nullptr; }
        cap = 0;
    }
    void ensure(size_t chunks, size_t budget_max_chunks, cudaStream_t cs) {
        const size_t max_c = budget_max_chunks > 0u ? budget_max_chunks : 1u;
        const size_t target = std::clamp<size_t>(chunks, 1u, max_c);
        if (target <= cap && cap <= max_c) return;
        release(cs);
        cudaGetLastError();
        const size_t mat = target * HV * CH * CH;
        if (cudaMalloc((void**) &A, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &P, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &gcum, (size_t) target * CH * HV * sizeof(float)) != cudaSuccess) {
            release(cs);
            int dev = 0;
            cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, device %d, %.1f of %.1f MiB free): %s\n",
                         target, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
        cap = target;
    }
    ~Ws() {
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
    }
};

Ws& ws(int dev) {
    static thread_local Ws w[8];
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

#if !defined(__HIPCC__)
int gdn_chunk_cc_of(int dev) {
    static std::atomic<int> cc[64]{};
    if (dev < 0 || dev >= 64) return 0;
    int v = cc[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = p.major * 10 + p.minor;
        cc[dev].store(v, std::memory_order_release);
    }
    return v;
}

#if defined(STRATA_EXPERIMENTAL_SM60)
int gdn_chunk_cc() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return gdn_chunk_cc_of(dev);
}
#endif
#endif

}  // namespace

bool gdn_chunk_available() {
#if defined(__HIPCC__)
    static std::atomic<int> mode_cache{INT_MIN};
    const int mode = gdn_env_int_cached(mode_cache, "STRATA_GDN_CHUNK", 2);
    return mode == 1 || mode == 2;
#elif !defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return gdn_chunk_cc() == 70;
#endif
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    if (T <= 0) return;
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
#if !defined(__HIPCC__)
    const bool wmma_ok = gdn_chunk_cc_of(dev) == 70;
    static std::atomic<int> forced_cache{INT_MIN};
    const int forced = wmma_ok ? gdn_env_int_cached(forced_cache, "STRATA_GDN_CHUNK", -1) : -1;
#else
    const bool wmma_ok = false;
    const int forced = -1;
#endif
    static std::mutex attr_mu;
    static std::atomic<bool> attr_done[64] = {};
    static std::atomic<bool> wmma_attr[64] = {};
    if (dev >= 0 && dev < 64 && !attr_done[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (!attr_done[dev].load(std::memory_order_relaxed)) {
            const cudaError_t ek = cudaFuncSetAttribute(gdn_chunk_kkt_kernel<false>,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        kKktSmemBytes);
            const cudaError_t ek_nt = cudaFuncSetAttribute(gdn_chunk_kkt_kernel<true>,
                                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                           kKktSmemBytes);
            (void) ek_nt;
#if !defined(__HIPCC__)
            const cudaError_t ew = cudaFuncSetAttribute(gdn_chunk_wmma_kernel,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize, WMMA_SMEM);
            wmma_attr[dev].store(ew == cudaSuccess, std::memory_order_relaxed);
#else
            wmma_attr[dev].store(false, std::memory_order_relaxed);
#endif
            cudaGetLastError();
            (void) ek;
            attr_done[dev].store(true, std::memory_order_release);
        }
    }
    const bool use_wmma = wmma_ok && forced != 2 && dev >= 0 && dev < 64 &&
                          wmma_attr[dev].load(std::memory_order_relaxed);
    Ws& w = ws(dev);
    const size_t chunks_total = (size_t) (T64 / CH);
    const size_t seg_cap = gdn_budget_max_chunks();
    const size_t seg_chunks = chunks_total < seg_cap ? (chunks_total ? chunks_total : 1u) : seg_cap;
    w.ensure(seg_chunks, seg_cap, cs);
    static std::atomic<int> prof_cache{INT_MIN};
    bool prof = gdn_env_int_cached(prof_cache, "STRATA_GDN_CHUNK_PROF", 0) != 0;
    cudaEvent_t pe0{}, pe1{};
    float ms[3] = {0, 0, 0};
    if (prof) {
        if (cudaEventCreate(&pe0) != cudaSuccess || cudaEventCreate(&pe1) != cudaSuccess) {
            if (pe0) { cudaEventDestroy(pe0); pe0 = nullptr; }
            if (pe1) { cudaEventDestroy(pe1); pe1 = nullptr; }
            cudaGetLastError();
            prof = false;
        }
    }
    auto prof_end = [&](int idx, bool restart) {
        if (!prof) return;
        cudaEventRecord(pe1, cs);
        cudaEventSynchronize(pe1);
        float dt = 0.0f;
        cudaEventElapsedTime(&dt, pe0, pe1);
        ms[idx] += dt;
        if (restart) cudaEventRecord(pe0, cs);
    };
    // One dynamic hint per invocation, not one getenv per segment.
    // A short final segment still uses its own byte threshold.
    auto segment_bytes = [](uint64_t nch) {
        const uint64_t seg_h_bytes = nch * CH * C * sizeof(float);
        const uint64_t seg_ap_bytes = 2ULL * nch * HV * CH * CH * sizeof(float);
        const uint64_t state_bytes = static_cast<uint64_t>(HV) * S * S * sizeof(float);
        return strata::kernels::saturating_add_u64(
            strata::kernels::saturating_add_u64(seg_h_bytes, seg_ap_bytes), state_bytes);
    };
    const bool roofline_on = gdn_gfx11_prefill_roofline_enabled();
    const bool stream_cold = !use_wmma &&
        (strata::kernels::kv_mall_stream_nt(segment_bytes(seg_chunks)) ||
         (roofline_on && (T64 >= kGdnLongPrefillStreamMinT || segment_bytes(seg_chunks) > strata::kernels::kUniversalKvMallSafeCapBytes)));
    const int64_t seg_tokens = (int64_t) seg_cap * CH;
    for (int64_t t0 = 0; t0 < T64; t0 += seg_tokens) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < (int64_t) seg_cap ? left : (int64_t) seg_cap);
        const int ntok = nch * CH;
        const bool nt_stream = stream_cold &&
            (roofline_on || segment_bytes((uint64_t) nch) > strata::kernels::kUniversalKvMallSafeCapBytes);
        if (prof) cudaEventRecord(pe0, cs);
        gdn_chunk_cumsum_kernel<<<dim3((unsigned) nch, HV), CH, 0, cs>>>(w.gcum, gate + t0 * HV, ntok);
        check("cumsum");
        prof_end(0, true);
#if !defined(__HIPCC__)
        if (use_wmma) {
            gdn_chunk_wmma_kernel<<<dim3(NSE, HV), 128, WMMA_SMEM, cs>>>(
                state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            check("wmma");
        } else
#endif
        {
            if (nt_stream) {
                gdn_chunk_kkt_kernel<true><<<dim3((unsigned) nch, HV), kKktThreads, (size_t) kKktSmemBytes, cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            } else {
                gdn_chunk_kkt_kernel<false><<<dim3((unsigned) nch, HV), kKktThreads, (size_t) kKktSmemBytes, cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            }
            check("kkt");
        }
        prof_end(1, true);
        if (!use_wmma) {
            if (nt_stream) {
                gdn_chunk_fwd_kernel<true><<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                          w.gcum, w.A, w.P, nch);
            } else {
                gdn_chunk_fwd_kernel<false><<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                           w.gcum, w.A, w.P, nch);
            }
            check("fwd");
        }
        prof_end(2, false);
    }
    // Reclaim transient scratch when explicitly requested or when free VRAM dips below Wave 1 headroom
    // so decode-resident experts are never evicted after 16K/32K/128K prefill.
    bool reclaim_now = gdn_scratch_reclaim_after_prefill();
    if (!reclaim_now && T64 >= kGdnLongPrefillStreamMinT) {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < strata::core::kRx7800XtDefaultVramHeadroomBytes) {
            reclaim_now = true;
        }
        (void) cudaGetLastError();
    }
    if (reclaim_now) w.release(cs);
    if (prof) {
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                    ms[1], ms[2]);
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

}  // namespace strata::prefill
