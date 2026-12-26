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

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/kv_mall_hint.hpp"

#include "strata/core/hip_wave32_primitives.cuh"
#if defined(__HIP_PLATFORM_AMD__)
#include "swift_prefill_w3w4_unified_wiring_gfx1101.hpp"
#include "swift_w7_prefill_callsite_bridge_gfx1101.hpp"
#include "kernels/hip/swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave 5 default-ON runtime config for gfx1101 (single-stage, 2-wave Wave32 safe default, FP32/BF16 only — never FP8).
inline constexpr ::strata::gfx1101::ext_wave5::LinearAttnChunkConfig kWave5ChunkCfgBf16{64, 16, 32, 32, 1, 2, 2};
inline constexpr ::strata::gfx1101::ext_wave5::LinearAttnChunkConfig kWave5ChunkCfgFp32{64, 16, 32, 32, 1, 2, 4};
static_assert(kWave5ChunkCfgBf16.stages == 1 && kWave5ChunkCfgBf16.num_waves == 2 &&
              kWave5ChunkCfgBf16.elem_bytes == 2 && kWave5ChunkCfgBf16.fits_gfx1101());
static_assert(kWave5ChunkCfgFp32.stages == 1 && kWave5ChunkCfgFp32.num_waves == 2 &&
              kWave5ChunkCfgFp32.elem_bytes == 4 && kWave5ChunkCfgFp32.fits_gfx1101());
#endif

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
static_assert(CH % kWarpSize == 0 && NS % kWarpSize == 0, "gdn_chunk Wave32 geometry multiple");
// Numerical guard thresholds for WY chunk recurrence (bit-exact ΔKLD=0 for all normal finite inputs).
constexpr float kSubnormalFlushThresh = 1.17549435e-38f;  // FLT_MIN
constexpr float kSafeExpMin = -80.0f;
// Wave s11p33: causal GDN decay gcum_t - gcum_s <= 0; clamp upper bound at 0.0f to prevent Gram blowup.
constexpr float kSafeExpMax = 0.0f;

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

#if defined(__HIP_PLATFORM_AMD__)
__device__ __forceinline__ float gdn_wave5_safe_exp2_decay(float g_last_log2, float g_tok_log2,
                                                           bool token_valid) {
    if (!token_valid) return 0.0f;
    const float diff_log2 = g_last_log2 - g_tok_log2;
    if (!isfinite(diff_log2)) return 0.0f;
    constexpr float kMinLog2 = kSafeExpMin * ::strata::gfx1101::ext_wave5::kRcpLn2;
    constexpr float kMaxLog2 = kSafeExpMax * ::strata::gfx1101::ext_wave5::kRcpLn2;
    const float clamped = fminf(fmaxf(diff_log2, kMinLog2), kMaxLog2);
    const float e = exp2f(clamped);
    return (e < kSubnormalFlushThresh) ? 0.0f : ((e > 1.0f) ? 1.0f : e);
}
#endif

__device__ __forceinline__ float gdn_safe_exp(float x) {
    if (!isfinite(x)) return 0.0f;
#if defined(__HIP_PLATFORM_AMD__)
    return gdn_wave5_safe_exp2_decay(x * ::strata::gfx1101::ext_wave5::kRcpLn2, 0.0f, true);
#else
    const float clamped = fminf(fmaxf(x, kSafeExpMin), kSafeExpMax);
    constexpr float kLog2eHi = 1.4426950216293335f;
    constexpr float kLog2eLo = 1.925963033500011e-08f;
    const float hi = clamped * kLog2eHi;
    const float hi_err = fmaf(clamped, kLog2eHi, -hi);
    const float n_f = rintf(hi);
    const float r = fmaf(clamped, kLog2eLo, (hi - n_f) + hi_err);
    const float e = ldexpf(exp2f(r), static_cast<int>(n_f));
    return (e < kSubnormalFlushThresh) ? 0.0f : ((e > 1.0f) ? 1.0f : e);
#endif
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
    if ((int) blockIdx.x * CH >= ntok) return;
    const int lt = blockIdx.x * CH + tid;
    const float raw = lt < ntok ? __ldg(gate + (size_t) lt * HV + h) : 0.0f;
    float val = gdn_wave32_inclusive_scan(gdn_sanitize_finite(raw), lane);
    __shared__ alignas(16) float wave0_total;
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
static_assert(kKktThreads % kWarpSize == 0, "gdn_chunk_kkt_kernel Wave32 threadblock multiple");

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
    const float* gcum_ch = gcum + base * HV + hh;
    const float* beta_ch = beta + base * HV + hh;
    // Folded-rectangle bijection over CH*(CH/2)=2048 lower-triangular pairs + 32 diagonal entries:
    // eliminates 50% idle masked-off lanes while preserving bit-exact dot-product FMA order.
    static_assert((CH & 1) == 0, "gdn_chunk_kkt_kernel folded triangular mapping requires even CH");
    for (int p = threadIdx.x; p < CH * (CH / 2); p += blockDim.x) {
        const int r = p / CH, c = p % CH;
        const int t = (c <= r) ? r : (CH - 1 - r);
        const int s = (c <= r) ? c : (CH - 1 - c);
#if defined(__HIP_PLATFORM_AMD__)
        const float g_t = __ldg(gcum_ch + (size_t) t * HV);
        const float g_s = __ldg(gcum_ch + (size_t) s * HV);
        const float dec = gdn_wave5_safe_exp2_decay(
            g_t * ::strata::gfx1101::ext_wave5::kRcpLn2,
            g_s * ::strata::gfx1101::ext_wave5::kRcpLn2,
            isfinite(g_t) && isfinite(g_s));
#else
        const float dec = gdn_safe_exp(__ldg(gcum_ch + (size_t) t * HV) - __ldg(gcum_ch + (size_t) s * HV));
#endif
        if (s < t) {
            float qk_dot = 0.0f, kk_dot = 0.0f;
            kkt_dot_qk_kk_swizzled(qs, ks, t, s, qk_dot, kk_dot);
            Pp[t * CH + s] = gdn_sanitize_finite(qk_dot * dec);
            Ap[t * CH + s] = gdn_sanitize_finite(kk_dot * dec * __ldg(beta_ch + (size_t) t * HV));
        } else {
            Pp[t * CH + s] = gdn_sanitize_finite(kkt_dot_swizzled(qs, t, ks, s) * dec);
        }
    }
    if (threadIdx.x < (CH / 2)) {
        const int t = (CH / 2) + threadIdx.x;
        const float g = __ldg(gcum_ch + (size_t) t * HV);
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
// 42.5 KiB (43,520 B) LDS limits gfx1101 to 1 WG/CU; minBlocks=1 avoids needless VGPR spilling on W[32].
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
    const float* h_q_base = h + (size_t) qh * S + (size_t) w * NS;
    const float* h_k_base = h_q_base + (size_t) HK * S;
    const float* h_v_base = h + (size_t) 2 * HK * S + (size_t) hh * S + col;
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float* gcum_ch = gcum + base * HV + hh;
        const float* beta_ch = beta + base * HV + hh;
        const float* h_q_ch = h_q_base + base * C;
        const float* h_k_ch = h_k_base + base * C;
        const float* h_v_ch = h_v_base + base * C;
        float* oc_ch = oc + (base * HV + hh) * S + col;
        const float sg = __ldg(gcum_ch + (size_t) (CH - 1) * HV);  // sigma: the chunk's total log-decay
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH * CH);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH * CH);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i4 = threadIdx.x; i4 < (CH * CH) / 4; i4 += blockDim.x) {
            As4[i4] = __ldg(Ap4 + i4);
            Ps4[i4] = __ldg(Pp4 + i4);
        }
        if (threadIdx.x < CH) {
            const float gc = __ldg(gcum_ch + (size_t) threadIdx.x * HV);
#if defined(__HIP_PLATFORM_AMD__)
            const float gc_log2 = gc * ::strata::gfx1101::ext_wave5::kRcpLn2;
            const float sg_log2 = sg * ::strata::gfx1101::ext_wave5::kRcpLn2;
            const bool valid = isfinite(gc) && isfinite(sg);
            ex[threadIdx.x][0] = gdn_wave5_safe_exp2_decay(gc_log2, 0.0f, isfinite(gc));
            ex[threadIdx.x][1] = gdn_wave5_safe_exp2_decay(sg_log2, gc_log2, valid);
#else
            ex[threadIdx.x][0] = gdn_safe_exp(gc);
            ex[threadIdx.x][1] = gdn_safe_exp(sg - gc);
#endif
        }
        STRATA_HIP_LDS_BARRIER();
        const float sg_exp = ex[CH - 1][0];  // exp(sigma)
        for (int t = 0; t < CH; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(h_k_ch + (size_t) t * C);
            const float4* qt4 = reinterpret_cast<const float4*>(h_q_ch + (size_t) t * C);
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
                const float b = __ldg(beta_ch + (size_t) t * HV);
                const float v_t = __ldg(h_v_ch + (size_t) t * C);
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
            oc_ch[(size_t) t * HV * S] = gdn_sanitize_finite(o * rsqrt_S);
        }
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(h_k_ch + (size_t) s * C);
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
    extern __shared__ __align__(16) unsigned char smem[];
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
    __syncthreads();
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
        __syncthreads();
        for (int i = threadIdx.x; i < S * NS; i += blockDim.x) W16[i] = __float2half_rn(Ug[i]);
        __syncthreads();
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
                __syncthreads();
                for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
                    const int t = p / CH, s = p % CH;
                    const float dec = gdn_safe_exp(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
                    if (pass)
                        Ps[t * CH + s] = s <= t ? __float2half_rn(Ug[t * CH + s] * dec) : __float2half_rn(0.0f);
                    else if (s < t)
                        As[t * CH + s] = __float2half_rn(Ug[t * CH + s] * dec * beta[(base + t) * HV + hh]);
                }
                __syncthreads();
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
            __syncthreads();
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
        __syncthreads();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) dlt16[i] = __float2half_rn(dlt[i]);
        __syncthreads();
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
        __syncthreads();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int t = i / NS;
            oc[((base + t) * HV + hh) * S + j0 + (i % NS)] = gdn_sanitize_finite(
                (Ug[S * NS + i] + gdn_safe_exp(gcum[(base + t) * HV + hh]) * Ug[(64 + t) * NS + (i % NS)]) * rsqrt_S);
        }
        __syncthreads();
        for (int i = threadIdx.x; i < CH * NS; i += blockDim.x) {
            const int s = i / NS;
            dlt16[i] = __float2half_rn(__half2float(dlt16[i]) * gdn_safe_exp(sg - gcum[(base + s) * HV + hh]));
        }
        const float sg_exp = gdn_safe_exp(sg);
        __syncthreads();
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
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nj = 0; nj < 2; ++nj)
            wmma::store_matrix_sync(Ug + (size_t) (w * 32 + 16 * mi) * NS + 16 * nj, wF[mi][nj], NS,
                                    wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < S * NS; i += blockDim.x) {
        const int r = i / NS, j = i % NS;
        state[(size_t) r * HV * S + (size_t) hh * S + j0 + j] = gdn_sanitize_finite(Ug[i]);
    }
#endif
}
#endif  // !HIPCC

struct Ws {
    float* A = nullptr;      // [SEG][HV][CH][CH]
    float* P = nullptr;      // [SEG][HV][CH][CH]
    float* gcum = nullptr;   // [SEG*CH][HV]
    size_t cap = 0;          // in chunks
    void ensure(size_t chunks, cudaStream_t cs) {
        last_cs = cs;
        if (chunks <= cap) return;
        constexpr size_t kChunkMatElems = (size_t) HV * CH * CH;
        if (chunks > (SIZE_MAX / sizeof(float)) / kChunkMatElems) {
            std::fprintf(stderr, "gdn_chunk: workspace size overflow (%zu chunks)\n", chunks);
            std::exit(1);
        }
        if (A || P || gcum) {
            if (cudaStreamQuery(cs) == cudaErrorNotReady) (void) cudaStreamSynchronize(cs);
        }
        if (A) { cudaFree(A); A = nullptr; }
        if (P) { cudaFree(P); P = nullptr; }
        if (gcum) { cudaFree(gcum); gcum = nullptr; }
        cap = 0;
        cudaGetLastError();
        const size_t mat = chunks * kChunkMatElems;
        cudaError_t err = cudaMalloc((void**) &A, mat * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc((void**) &P, mat * sizeof(float));
        if (err == cudaSuccess) err = cudaMalloc((void**) &gcum, (size_t) chunks * CH * HV * sizeof(float));
        if (err != cudaSuccess) {
            int dev = 0;
            (void) cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            (void) cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, device %d, %.1f of %.1f MiB free): %s\n",
                         chunks, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(err));
            std::exit(1);
        }
        cap = chunks;
    }
    cudaStream_t last_cs = nullptr;
    ~Ws() {
        if ((A || P || gcum) && last_cs && cudaStreamQuery(last_cs) == cudaErrorNotReady)
            (void) cudaStreamSynchronize(last_cs);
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
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = p.major * 10 + p.minor;
        cc[dev].store(v, std::memory_order_relaxed);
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

int parse_env_int(const char* name, int fallback) {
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

}  // namespace

bool gdn_chunk_available() {
#if defined(__HIPCC__)
    static const int mode = parse_env_int("STRATA_GDN_CHUNK", 2);
    return mode == 1 || mode == 2;
#elif !defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return gdn_chunk_cc() == 70;
#endif
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    if (T <= 0 || !state || !h || !gate || !beta || !oc) return;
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
    const int forced = wmma_ok ? parse_env_int("STRATA_GDN_CHUNK", -1) : -1;
#else
    const bool wmma_ok = false;
    const int forced = -1;
#endif
#if defined(__HIP_PLATFORM_AMD__)
    // Track 7 (S11P28): W4/W6/W11 GDN prefill runtime dispatch hooks (SCR = 0 B,
    // zero dynamic allocations during HIP-Graph capture).
    const bool gdn_w4_kvq_hook = w3w4_wiring::gdn_kvq_w4::gdn_kvq_w4_env_enabled();
    const bool gdn_w6_chunk64_hook = w7_bridge::w7_should_use_gdn_chunk64_w6(CH, S, S);
    const bool gdn_w11_nospill_hook =
        strata::kernels::swift_w11_gdn_chunk_wmma_nospill::env_enabled() &&
        strata::kernels::swift_w11_gdn_chunk_wmma_nospill::DefaultBudget::is_zero_spill();
    (void) gdn_w4_kvq_hook;
    (void) gdn_w6_chunk64_hook;
    (void) gdn_w11_nospill_hook;

    namespace w5 = ::strata::gfx1101::ext_wave5;
    constexpr uint32_t kFwdLdsBytes =
        static_cast<uint32_t>((2 * 2 * 4 * NS + CH * NS + CH * CH + CH * CH + CH * 2) * sizeof(float));
    constexpr uint32_t kCumsumThreadsW5 = static_cast<uint32_t>(kWave5ChunkCfgFp32.num_waves) * w5::kWaveSize;
    constexpr uint32_t kFwdThreadsW5 = 128u;
    constexpr uint32_t kKktThreadsW5 = static_cast<uint32_t>(kKktThreads);
    constexpr uint32_t kCumsumWps = w5::estimated_waves_per_simd_cu_mode(kCumsumThreadsW5, 32u, 16u);
    constexpr uint32_t kKktWps =
        w5::estimated_waves_per_simd_cu_mode(kKktThreadsW5, w5::kTargetMaxVgpr, static_cast<uint32_t>(kKktSmemBytes));
    constexpr uint32_t kFwdWps =
        w5::estimated_waves_per_simd_cu_mode(kFwdThreadsW5, w5::kTargetMaxVgpr, kFwdLdsBytes);
    static_assert(kWave5ChunkCfgFp32.bt == CH && kWave5ChunkCfgFp32.bk == NS && kWave5ChunkCfgFp32.bv == NS);
    static_assert(kCumsumWps >= 1u && kKktWps >= 1u && kFwdWps >= 1u);
    const bool wave5_runtime_ok =
        kWave5ChunkCfgFp32.fits_gfx1101() &&
        kWave5ChunkCfgFp32.stages == 1 &&
        kWave5ChunkCfgFp32.num_waves == 2 &&
        (kWave5ChunkCfgFp32.elem_bytes == 4 || kWave5ChunkCfgFp32.elem_bytes == 2) &&
        kCumsumWps >= 1u && kKktWps >= 1u && kFwdWps >= 1u;
    const unsigned launch_cumsum_threads = wave5_runtime_ok ? kCumsumThreadsW5 : static_cast<unsigned>(CH);
    const unsigned launch_kkt_threads = wave5_runtime_ok ? kKktThreadsW5 : static_cast<unsigned>(kKktThreads);
    const unsigned launch_fwd_threads = wave5_runtime_ok ? kFwdThreadsW5 : 128u;
#else
    const unsigned launch_cumsum_threads = static_cast<unsigned>(CH);
    const unsigned launch_kkt_threads = static_cast<unsigned>(kKktThreads);
    const unsigned launch_fwd_threads = 128u;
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
    w.ensure(chunks_total < SEG ? (chunks_total ? chunks_total : 1) : SEG, cs);
    const bool prof_init = []() { const char* prof_env = std::getenv("STRATA_GDN_CHUNK_PROF"); return prof_env != nullptr && prof_env[0] != '\0' && prof_env[0] != '0'; }();
    bool prof = prof_init;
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
        if (cudaEventRecord(pe1, cs) != cudaSuccess) { (void) cudaGetLastError(); prof = false; return; }
        const cudaError_t q = cudaEventQuery(pe1);
        if (q == cudaErrorNotReady) {
            if (cudaEventSynchronize(pe1) != cudaSuccess) { (void) cudaGetLastError(); prof = false; return; }
        } else if (q != cudaSuccess) {
            (void) cudaGetLastError();
            prof = false;
            return;
        }
        float dt = 0.0f;
        if (cudaEventElapsedTime(&dt, pe0, pe1) == cudaSuccess) ms[idx] += dt;
        else (void) cudaGetLastError();
        if (restart && cudaEventRecord(pe0, cs) != cudaSuccess) { (void) cudaGetLastError(); prof = false; }
    };
    // One dynamic hint per invocation, not one getenv per 2048-token
    // segment. A short final segment still uses its own byte threshold.
    auto segment_bytes = [](uint64_t nch) {
        const uint64_t seg_h_bytes = nch * CH * C * sizeof(float);
        const uint64_t seg_ap_bytes = 2ULL * nch * HV * CH * CH * sizeof(float);
        const uint64_t state_bytes = static_cast<uint64_t>(HV) * S * S * sizeof(float);
        return strata::kernels::saturating_add_u64(
            strata::kernels::saturating_add_u64(seg_h_bytes, seg_ap_bytes), state_bytes);
    };
    const bool stream_cold = !use_wmma && strata::kernels::kv_mall_stream_nt(
        segment_bytes(chunks_total < SEG ? chunks_total : SEG));
    for (int64_t t0 = 0; t0 < T64; t0 += (int64_t) SEG * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < SEG ? left : SEG);
        const int ntok = nch * CH;
        const bool nt_stream = stream_cold && segment_bytes(nch) > strata::kernels::kUniversalKvMallSafeCapBytes;
        if (prof) cudaEventRecord(pe0, cs);
        gdn_chunk_cumsum_kernel<<<dim3((unsigned) nch, HV), launch_cumsum_threads, 0, cs>>>(w.gcum, gate + t0 * HV, ntok);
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
                gdn_chunk_kkt_kernel<true><<<dim3((unsigned) nch, HV), launch_kkt_threads, (size_t) kKktSmemBytes, cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            } else {
                gdn_chunk_kkt_kernel<false><<<dim3((unsigned) nch, HV), launch_kkt_threads, (size_t) kKktSmemBytes, cs>>>(
                    w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
            }
            check("kkt");
        }
        prof_end(1, true);
        if (!use_wmma) {
            if (nt_stream) {
                gdn_chunk_fwd_kernel<true><<<dim3(NSE, HV), launch_fwd_threads, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                          w.gcum, w.A, w.P, nch);
            } else {
                gdn_chunk_fwd_kernel<false><<<dim3(NSE, HV), launch_fwd_threads, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                                           w.gcum, w.A, w.P, nch);
            }
            check("fwd");
        }
        prof_end(2, false);
    }
    if (prof) {
#if defined(__HIP_PLATFORM_AMD__)
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms (w5=%d wps=%u/%u/%u)\n",
                    (long long) T, ms[0], ms[1], ms[2], wave5_runtime_ok ? 1 : 0,
                    kCumsumWps, kKktWps, kFwdWps);
#else
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                    ms[1], ms[2]);
#endif
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

}  // namespace strata::prefill
