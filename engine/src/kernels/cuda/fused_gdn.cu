// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/gdn_replay_ssm.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

inline bool env_eq1(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

// Shelf RDNA3 Wave32 GDN optimizations: default ON on AMD HIP (gfx1101), opt-out via STRATA_SHELF_GDN_OPT=0.
inline bool shelf_gdn_opt_enabled() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const char* e = std::getenv("STRATA_SHELF_GDN_OPT");
    return e == nullptr || e[0] != '0' || e[1] != '\0';
#else
    return false;
#endif
}

inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
}

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread
constexpr int kGdnLdsStride = S + 1;  // +1 float padding (129 dwords, gcd(129, 32) == 1) for bank-conflict-free LDS
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "fused_gdn requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#if defined(__gfx1101__) || defined(__HIP_PLATFORM_AMD__)
#define STRATA_GDN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_GDN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Bit-exact Wave32 butterfly reduction (XOR 16 -> 8 -> 4 -> 2 -> 1):
// Uses native RDNA3 DPP + permlanex16 (zero LDS traffic) on gfx1101,
// falling back to __shfl_xor_sync on CUDA (sm_86 / NVIDIA).
__device__ __forceinline__ float gdn_wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, true));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

__device__ __forceinline__ float gdn_wave32_shfl(float v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xffffffffu, v, src_lane, 32);
#endif
}

// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.
template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(S * RG, 2) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                               const float* __restrict__ k, const float* __restrict__ v,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ z,
                                                               const float* __restrict__ gamma, float eps,
                                                               float* __restrict__ y, int h_k, int h_v) {
    alignas(16) __shared__ float sk[S], sq[S];
    __shared__ __align__(16) float red_kv[RG][kGdnLdsStride];
    __shared__ __align__(16) float red_o[RG][kGdnLdsStride];
    __shared__ __align__(16) float wsum[S * RG / 32];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) + sizeof(wsum) <= kGfx1101MaxLdsBytes,
                  "gdn_step_norm_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    if (tid < (S >> 2)) {
        reinterpret_cast<float4*>(sk)[tid] = __ldg(reinterpret_cast<const float4*>(k + (size_t) qh * S) + tid);
        reinterpret_cast<float4*>(sq)[tid] = __ldg(reinterpret_cast<const float4*>(q + (size_t) qh * S) + tid);
    }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    STRATA_HIP_LDS_BARRIER();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][col] = kv;
    STRATA_HIP_LDS_BARRIER();
    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][col] = o;
    STRATA_HIP_LDS_BARRIER();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127 (4 uniform Wave32s).
    if (tid < S) {
        sq_part = gdn_wave32_sum(sq_part);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    }
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
        const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        const float zz = z[head * S + col];
        if constexpr (SILU) y[head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        else y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

__global__ void STRATA_GDN_LAUNCH_BOUNDS(S, 4) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps) {
    __shared__ __align__(16) float part[S / 32];
    static_assert(sizeof(part) <= kGfx1101MaxLdsBytes, "gdn_conv_l2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    const float4 wv = __ldg(reinterpret_cast<const float4*>(w) + c);
    float sum = v0 * wv.x + v1 * wv.y + v2 * wv.z + x * wv.w;
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        const float sq = gdn_wave32_sum(y * y);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        STRATA_HIP_LDS_BARRIER();
        const float ss = part[0] + part[1] + part[2] + part[3];
        const float denom = fmaxf(ss + eps, kGdnSubnormalFloor);
        y *= isfinite(denom) ? rsqrtf(denom) : 0.0f;
    }
    h[c] = y;
}

__device__ __forceinline__ void gdn_ab_row_impl(int row, int lane, const float* __restrict__ x,
                                                const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                float* __restrict__ gate, float* __restrict__ beta, int n, int h_v) {
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = __ldg(reinterpret_cast<const float4*>(x + j * 8));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(x + j * 8 + 4));
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    acc = gdn_wave32_sum(acc);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : (v < -88.0f ? 0.0f : log1pf(__expf(v)));
        gate[r] = sp * ssm_a[r];
    }
}

__global__ void STRATA_GDN_LAUNCH_BOUNDS(256, 2) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    gdn_ab_row_impl(blockIdx.x * 8 + (threadIdx.x >> 5), threadIdx.x & 31, x, wa, wb, dt, ssm_a, gate, beta, n, h_v);
}

// Opt-in STRATA_GDN_AB_SMALLBLK=1 (Delta-KLD=0): 1 Wave32 per block (64 blocks for Qwen4 hv=32) saturating all 60 CUs on gfx1101.
__global__ void STRATA_GDN_LAUNCH_BOUNDS(32, 4) gdn_ab_smallblk_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                                       const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                                       const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                                       float* __restrict__ beta, int n, int h_v) {
    gdn_ab_row_impl(blockIdx.x, threadIdx.x & 31, x, wa, wb, dt, ssm_a, gate, beta, n, h_v);
}

inline void check_cuda(const char* tag) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", tag, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

// Shelf conv1d.hip port: 1 Wave32 per 128-ch head, 4 contiguous channels/lane via 128-bit float4
// (3x float4 coalesced history load/store, 4x float4 weight load, zero LDS, zero barriers for Q/K L2 norm).
__global__ void STRATA_GDN_LAUNCH_BOUNDS(32, 8) gdn_conv_l2_shelf_vec4_kernel(
    float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, int qk_heads, float eps) {
    const int head = blockIdx.x;
    const int lane = threadIdx.x;  // 0..31
    const int c0 = head * S + lane * 4;
    float4* const h4 = reinterpret_cast<float4*>(hist + (size_t) c0 * 3);
    const float4 hb0 = h4[0];
    const float4 hb1 = h4[1];
    const float4 hb2 = h4[2];
    const float4 xv = __ldg(reinterpret_cast<const float4*>(qkv + c0));
    const float4* const w4 = reinterpret_cast<const float4*>(w) + c0;
    const float4 w0 = __ldg(w4 + 0);
    const float4 w1 = __ldg(w4 + 1);
    const float4 w2 = __ldg(w4 + 2);
    const float4 w3 = __ldg(w4 + 3);
    const float sum0 = hb0.x * w0.x + hb0.y * w0.y + hb0.z * w0.z + xv.x * w0.w;
    const float sum1 = hb0.w * w1.x + hb1.x * w1.y + hb1.y * w1.z + xv.y * w1.w;
    const float sum2 = hb1.z * w2.x + hb1.w * w2.y + hb2.x * w2.z + xv.z * w2.w;
    const float sum3 = hb2.y * w3.x + hb2.z * w3.y + hb2.w * w3.z + xv.w * w3.w;
    h4[0] = make_float4(hb0.y, hb0.z, xv.x, hb1.x);
    h4[1] = make_float4(hb1.y, xv.y, hb1.w, hb2.x);
    h4[2] = make_float4(xv.z, hb2.z, hb2.w, xv.w);
    float y0 = sum0 / (1.0f + __expf(-sum0));
    float y1 = sum1 / (1.0f + __expf(-sum1));
    float y2 = sum2 / (1.0f + __expf(-sum2));
    float y3 = sum3 / (1.0f + __expf(-sum3));
    if (head < qk_heads) {
        const float ss = gdn_wave32_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
        const float denom = fmaxf(ss + eps, kGdnSubnormalFloor);
        const float inv = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        y0 *= inv;
        y1 *= inv;
        y2 *= inv;
        y3 *= inv;
    }
    reinterpret_cast<float4*>(h + c0)[0] = make_float4(y0, y1, y2, y3);
}

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    if (shelf_gdn_opt_enabled() && is_aligned_16(history) && is_aligned_16(qkv) && is_aligned_16(conv_w) && is_aligned_16(h)) {
        gdn_conv_l2_shelf_vec4_kernel<<<(unsigned) (channels / S), 32, 0, (cudaStream_t) stream>>>(
            history, qkv, conv_w, h, qk_heads, eps);
    } else {
        gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    }
    check_cuda("fused_gdn_conv_l2");
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    if (shelf_gdn_opt_enabled() || env_eq1("STRATA_GDN_AB_SMALLBLK")) {
        gdn_ab_smallblk_kernel<<<(unsigned) (2 * h_v), 32, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                        beta, n_embd, h_v);
    } else {
        gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                         beta, n_embd, h_v);
    }
    check_cuda("fused_gdn_ab");
}

// Opt-in STRATA_GDN_STEP_SPLIT=1 (Wave M1-D1, Delta-KLD=0): 2 blocks/head (64 blocks for Qwen4 HV=32 -> 60-CU saturation on gfx1101)
// + 128-thread 0-idle-wave RMS norm & gate epilogue.
constexpr int kSplitCols = 64;
constexpr int kSplitLdsStride = kSplitCols + 1;

__global__ void STRATA_GDN_LAUNCH_BOUNDS(kSplitCols * RG, 2) gdn_step_split2_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v) {
    alignas(16) __shared__ float sk[S], sq[S];
    __shared__ __align__(16) float red_kv[RG][kSplitLdsStride];
    __shared__ __align__(16) float red_o[RG][kSplitLdsStride];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) <= kGfx1101MaxLdsBytes,
                  "gdn_step_split2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int lc = threadIdx.x;               // 0..63
    const int col = blockIdx.y * kSplitCols + lc;
    const int rg = threadIdx.y;               // 0..3
    const int tid = rg * kSplitCols + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    if (tid < (S >> 2)) {
        reinterpret_cast<float4*>(sk)[tid] = __ldg(reinterpret_cast<const float4*>(k + (size_t) qh * S) + tid);
        reinterpret_cast<float4*>(sq)[tid] = __ldg(reinterpret_cast<const float4*>(q + (size_t) qh * S) + tid);
    }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    STRATA_HIP_LDS_BARRIER();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][lc] = kv;
    STRATA_HIP_LDS_BARRIER();
    const float kv_col = red_kv[0][lc] + red_kv[1][lc] + red_kv[2][lc] + red_kv[3][lc];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][lc] = o;
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0) {
        y[head * S + col] = (red_o[0][lc] + red_o[1][lc] + red_o[2][lc] + red_o[3][lc]) * rsqrtf((float) S);
    }
}

template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(S, 4) gdn_step_out_norm_128_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y, int h_v) {
    __shared__ __align__(16) float wsum[S / 32];
    const int head = blockIdx.x, t = blockIdx.y, col = threadIdx.x;
    const size_t idx = ((size_t) t * h_v + head) * S + col;
    const float oc = y[idx];
    const float sq_part = gdn_wave32_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    STRATA_HIP_LDS_BARRIER();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
    const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
    const float zz = z[idx];
    if constexpr (SILU) y[idx] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
    else y[idx] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
}

// Opt-in STRATA_GDN_STATE_VEC2=1 (Wave T8, vLLM #72290-style, Delta-KLD=0.0):
// 64-bit uint2 vectorized state load/store (global_load_b64/global_store_b64, 2 cols/thread)
// with split-plane padded LDS (stride 65, plane stride 272 == 16 mod 32) eliminating 2-way LDS
// bank conflicts on Wave32 gfx1101 across all 30 GDN layers while preserving bit-exact outputs.
constexpr int kVec2Cols = S / 2;
constexpr int kVec2LdsStride = kVec2Cols + 1;               // 65 dwords, gcd(65, 32) == 1
constexpr int kVec2PlaneStride = RG * kVec2LdsStride + 12;  // 272 dwords (16 mod 32) for 0-conflict Wave32 reads
static_assert(kVec2Cols * 2 == S, "S must be even for uint2 state vectorization");
static_assert((kVec2PlaneStride & 31) == 16, "kVec2PlaneStride must be 16 mod 32 for 0-conflict Wave32 LDS");

template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(kVec2Cols * RG, 2) gdn_step_norm_vec2_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int h_k, int h_v) {
    alignas(16) __shared__ float sk[S], sq[S];
    __shared__ __align__(16) float red_kv[2][kVec2PlaneStride];
    __shared__ __align__(16) float red_o[2][kVec2PlaneStride];
    __shared__ __align__(16) float wsum[S / 32];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) + sizeof(wsum) <= kGfx1101MaxLdsBytes,
                  "gdn_step_norm_vec2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int col2 = threadIdx.x;         // 0..63 (cols 2*col2, 2*col2+1)
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * kVec2Cols + col2;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    if (tid < (S >> 2)) {
        reinterpret_cast<float4*>(sk)[tid] = __ldg(reinterpret_cast<const float4*>(k + (size_t) qh * S) + tid);
        reinterpret_cast<float4*>(sq)[tid] = __ldg(reinterpret_cast<const float4*>(q + (size_t) qh * S) + tid);
    }
    float s0[RPG], s1[RPG];
    uint2* base2 = reinterpret_cast<uint2*>(state + ((size_t) (rg * RPG) * h_v + head) * S) + col2;
    const size_t row_stride2 = (size_t) h_v * kVec2Cols;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const uint2 raw = base2[r * row_stride2];
        s0[r] = __uint_as_float(raw.x);
        s1[r] = __uint_as_float(raw.y);
    }
    STRATA_HIP_LDS_BARRIER();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const float kr = sk[rg * RPG + r];
        kv0 = fmaf(s0[r], kr, kv0);
        kv1 = fmaf(s1[r], kr, kv1);
    }
    red_kv[0][rg * kVec2LdsStride + col2] = kv0;
    red_kv[1][rg * kVec2LdsStride + col2] = kv1;
    STRATA_HIP_LDS_BARRIER();
    const float kv_col0 = red_kv[0][0 * kVec2LdsStride + col2] + red_kv[0][1 * kVec2LdsStride + col2] +
                          red_kv[0][2 * kVec2LdsStride + col2] + red_kv[0][3 * kVec2LdsStride + col2];
    const float kv_col1 = red_kv[1][0 * kVec2LdsStride + col2] + red_kv[1][1 * kVec2LdsStride + col2] +
                          red_kv[1][2 * kVec2LdsStride + col2] + red_kv[1][3 * kVec2LdsStride + col2];
    const uint2 v_raw = reinterpret_cast<const uint2*>(v + (size_t) head * S)[col2];
    const float b = beta[head];
    const float delta0 = (__uint_as_float(v_raw.x) - g * kv_col0) * b;
    const float delta1 = (__uint_as_float(v_raw.y) - g * kv_col1) * b;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const float kr = sk[rg * RPG + r];
        const float qr = sq[rg * RPG + r];
        s0[r] = fmaf(g, s0[r], kr * delta0);
        s1[r] = fmaf(g, s1[r], kr * delta1);
        o0 = fmaf(s0[r], qr, o0);
        o1 = fmaf(s1[r], qr, o1);
        base2[r * row_stride2] = make_uint2(__float_as_uint(s0[r]), __float_as_uint(s1[r]));
    }
    red_o[0][rg * kVec2LdsStride + col2] = o0;
    red_o[1][rg * kVec2LdsStride + col2] = o1;
    STRATA_HIP_LDS_BARRIER();
    float oc = 0.0f, sq_part = 0.0f;
    if (tid < S) {
        const int plane = tid & 1;
        const int c_half = tid >> 1;
        oc = (red_o[plane][0 * kVec2LdsStride + c_half] + red_o[plane][1 * kVec2LdsStride + c_half] +
              red_o[plane][2 * kVec2LdsStride + c_half] + red_o[plane][3 * kVec2LdsStride + c_half]) *
             rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: threads 0..127 (4 uniform Wave32s) match gdn_step_norm_kernel bit-for-bit.
    if (tid < S) {
        sq_part = gdn_wave32_sum(sq_part);
        if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    }
    STRATA_HIP_LDS_BARRIER();
    if (tid < S) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
        const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        const size_t idx = (size_t) head * S + tid;
        const float zz = z[idx];
        if constexpr (SILU) y[idx] = oc * scale * gamma[tid] * (zz / (1.0f + __expf(-zz)));
        else y[idx] = oc * scale * gamma[tid] * (1.0f / (1.0f + __expf(-zz)));
    }
}

constexpr int kSplitVec2Cols = kSplitCols / 2;
constexpr int kSplitVec2LdsStride = kSplitVec2Cols + 1;  // 33 dwords, gcd(33, 32) == 1
static_assert(kSplitVec2Cols * 2 == kSplitCols, "kSplitCols must be even for uint2 state vectorization");
static_assert(kSplitVec2Cols * RG == S, "gdn_step_split2_vec2_kernel expects S threads/block");

__global__ void STRATA_GDN_LAUNCH_BOUNDS(kSplitVec2Cols * RG, 2) gdn_step_split2_vec2_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v) {
    alignas(16) __shared__ float sk[S], sq[S];
    __shared__ __align__(16) float red_kv[2][RG][kSplitVec2LdsStride];
    __shared__ __align__(16) float red_o[2][RG][kSplitVec2LdsStride];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) <= kGfx1101MaxLdsBytes,
                  "gdn_step_split2_vec2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int lc2 = threadIdx.x;                        // 0..31 (1 Wave32 per row group)
    const int col2 = blockIdx.y * kSplitVec2Cols + lc2; // 0..63
    const int rg = threadIdx.y;                         // 0..3
    const int tid = rg * kSplitVec2Cols + lc2;          // 0..127 == S
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    if (tid < (S >> 2)) {
        reinterpret_cast<float4*>(sk)[tid] = __ldg(reinterpret_cast<const float4*>(k + (size_t) qh * S) + tid);
        reinterpret_cast<float4*>(sq)[tid] = __ldg(reinterpret_cast<const float4*>(q + (size_t) qh * S) + tid);
    }
    float s0[RPG], s1[RPG];
    uint2* base2 = reinterpret_cast<uint2*>(state + ((size_t) (rg * RPG) * h_v + head) * S) + col2;
    const size_t row_stride2 = (size_t) h_v * kVec2Cols;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const uint2 raw = base2[r * row_stride2];
        s0[r] = __uint_as_float(raw.x);
        s1[r] = __uint_as_float(raw.y);
    }
    STRATA_HIP_LDS_BARRIER();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv0 = 0.0f, kv1 = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const float kr = sk[rg * RPG + r];
        kv0 = fmaf(s0[r], kr, kv0);
        kv1 = fmaf(s1[r], kr, kv1);
    }
    red_kv[0][rg][lc2] = kv0;
    red_kv[1][rg][lc2] = kv1;
    STRATA_HIP_LDS_BARRIER();
    const float kv_col0 = red_kv[0][0][lc2] + red_kv[0][1][lc2] + red_kv[0][2][lc2] + red_kv[0][3][lc2];
    const float kv_col1 = red_kv[1][0][lc2] + red_kv[1][1][lc2] + red_kv[1][2][lc2] + red_kv[1][3][lc2];
    const uint2 v_raw = reinterpret_cast<const uint2*>(v + (size_t) head * S)[col2];
    const float b = beta[head];
    const float delta0 = (__uint_as_float(v_raw.x) - g * kv_col0) * b;
    const float delta1 = (__uint_as_float(v_raw.y) - g * kv_col1) * b;
    float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        const float kr = sk[rg * RPG + r];
        const float qr = sq[rg * RPG + r];
        s0[r] = fmaf(g, s0[r], kr * delta0);
        s1[r] = fmaf(g, s1[r], kr * delta1);
        o0 = fmaf(s0[r], qr, o0);
        o1 = fmaf(s1[r], qr, o1);
        base2[r * row_stride2] = make_uint2(__float_as_uint(s0[r]), __float_as_uint(s1[r]));
    }
    red_o[0][rg][lc2] = o0;
    red_o[1][rg][lc2] = o1;
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0) {
        const float inv_sqrt_s = rsqrtf((float) S);
        const float oc0 = (red_o[0][0][lc2] + red_o[0][1][lc2] + red_o[0][2][lc2] + red_o[0][3][lc2]) * inv_sqrt_s;
        const float oc1 = (red_o[1][0][lc2] + red_o[1][1][lc2] + red_o[1][2][lc2] + red_o[1][3][lc2]) * inv_sqrt_s;
        reinterpret_cast<uint2*>(y + (size_t) head * S)[col2] = make_uint2(__float_as_uint(oc0), __float_as_uint(oc1));
    }
}

// ============================================================================================================
// Shelf EXP-11A port: Register-tiled 128B-aligned float4 GDN recurrence (v32_t128) + zero-LDS Wave32 norm epilogue.
// Default ON on AMD HIP (gfx1101) when pointers are 16B-aligned; opt-out via STRATA_SHELF_GDN_OPT=0.
//   - Grid: 4 * h_v blocks (128 blocks for h_v=32, 192 for h_v=48) -> full 60-CU saturation on RX 7800 XT.
//   - 128B MALL/L1 cache-line coalesced float4 state loads/stores (8 float4/wave-row = 32 cols/block).
//   - Zero sk/sq LDS storage (k/q held in 1 VGPR/lane + Wave32 __shfl), 1,040 B total LDS, 1 LDS barrier.
//   - Algebraic S_new^T q = g*(S^T q) + (k^T q)*delta computes kv & sq in a single global load pass.
constexpr int kShelfVTile = 32;
constexpr int kShelfV4 = kShelfVTile / 4;         // 8 float4s = 128 B exact cache line
constexpr int kShelfWarps = 4;
constexpr int kShelfThreads = kShelfWarps * 32;   // 128 threads
constexpr int kShelfRowsPerWave = S / kShelfWarps;// 32 rows/wave
constexpr int kShelfKStride = 32 / kShelfV4;      // 4 rows processed simultaneously per Wave32
constexpr int kShelfReps = kShelfRowsPerWave / kShelfKStride;  // 8 float4 state regs = 32 VGPRs
static_assert(S % kShelfVTile == 0 && kShelfVTile % 4 == 0 && kShelfRowsPerWave % kShelfKStride == 0);

struct ShelfDecodeLds {
    float4 kv[kShelfWarps][kShelfV4];
    float4 sq[kShelfWarps][kShelfV4];
    float kq[kShelfWarps];
};
static_assert(sizeof(ShelfDecodeLds) <= kGfx1101MaxLdsBytes,
              "ShelfDecodeLds exceeds gfx1101 64 KB/CU");

__global__ void STRATA_GDN_LAUNCH_BOUNDS(kShelfThreads, 2) gdn_step_shelf_v32_t128_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v) {
    __shared__ __align__(16) ShelfDecodeLds lds;
    const int vg = blockIdx.x & 3;
    const int head = blockIdx.x >> 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int lane_v4 = lane & (kShelfV4 - 1);
    const int lane_k = lane / kShelfV4;
    const int v0 = vg * kShelfVTile;
    const int k_wave_base = warp * kShelfRowsPerWave;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);

    const float kl = __ldg(k + (size_t) qh * S + k_wave_base + lane);
    const float ql = __ldg(q + (size_t) qh * S + k_wave_base + lane);
    const float kq_local = gdn_wave32_sum(kl * ql);

    float* const state_base = state + (size_t) head * S + v0 + lane_v4 * 4;
    const size_t row_stride = (size_t) h_v * S;

    float4 s_reg[kShelfReps];
    float4 kv_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 sq_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int r = 0; r < kShelfReps; ++r) {
        const int kk = k_wave_base + r * kShelfKStride + lane_k;
        const float4 sv = *reinterpret_cast<const float4*>(state_base + (size_t) kk * row_stride);
        s_reg[r] = sv;
        const int src_lane = r * kShelfKStride + lane_k;
        const float kr = gdn_wave32_shfl(kl, src_lane);
        const float qr = gdn_wave32_shfl(ql, src_lane);
        kv_acc.x = fmaf(sv.x, kr, kv_acc.x);
        kv_acc.y = fmaf(sv.y, kr, kv_acc.y);
        kv_acc.z = fmaf(sv.z, kr, kv_acc.z);
        kv_acc.w = fmaf(sv.w, kr, kv_acc.w);
        sq_acc.x = fmaf(sv.x, qr, sq_acc.x);
        sq_acc.y = fmaf(sv.y, qr, sq_acc.y);
        sq_acc.z = fmaf(sv.z, qr, sq_acc.z);
        sq_acc.w = fmaf(sv.w, qr, sq_acc.w);
    }

    // Intra-wave reduction across lane_k = 0..3 (XOR 8 via RDNA3 DPP, XOR 16 via permlanex16).
    kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.x);
    kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.y);
    kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.z);
    kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.w);
    sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.x);
    sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.y);
    sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.z);
    sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.w);

    kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.x);
    kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.y);
    kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.z);
    kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.w);
    sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.x);
    sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.y);
    sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.z);
    sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.w);

    if (lane_k == 0) {
        lds.kv[warp][lane_v4] = kv_acc;
        lds.sq[warp][lane_v4] = sq_acc;
    }
    if (lane == 0) {
        lds.kq[warp] = kq_local;
    }
    STRATA_HIP_LDS_BARRIER();

    float4 kv_sum = lds.kv[0][lane_v4];
    float4 sq_sum = lds.sq[0][lane_v4];
    float kq_dot = lds.kq[0];
#pragma unroll
    for (int w = 1; w < kShelfWarps; ++w) {
        const float4 kvw = lds.kv[w][lane_v4];
        const float4 sqw = lds.sq[w][lane_v4];
        kv_sum.x += kvw.x; kv_sum.y += kvw.y; kv_sum.z += kvw.z; kv_sum.w += kvw.w;
        sq_sum.x += sqw.x; sq_sum.y += sqw.y; sq_sum.z += sqw.z; sq_sum.w += sqw.w;
        kq_dot += lds.kq[w];
    }

    const float g_raw = __expf(__ldg(gate + head));
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    const float b = __ldg(beta + head);
    const float4 vv = __ldg(reinterpret_cast<const float4*>(v + (size_t) head * S + v0) + lane_v4);
    const float4 delta = make_float4((vv.x - g * kv_sum.x) * b, (vv.y - g * kv_sum.y) * b,
                                     (vv.z - g * kv_sum.z) * b, (vv.w - g * kv_sum.w) * b);

    if (warp == 0 && lane_k == 0) {
        const float inv_sqrt_s = rsqrtf((float) S);
        const float4 out4 = make_float4(fmaf(sq_sum.x, g, delta.x * kq_dot) * inv_sqrt_s,
                                        fmaf(sq_sum.y, g, delta.y * kq_dot) * inv_sqrt_s,
                                        fmaf(sq_sum.z, g, delta.z * kq_dot) * inv_sqrt_s,
                                        fmaf(sq_sum.w, g, delta.w * kq_dot) * inv_sqrt_s);
        reinterpret_cast<float4*>(y + (size_t) head * S + v0)[lane_v4] = out4;
    }

#pragma unroll
    for (int r = 0; r < kShelfReps; ++r) {
        const int kk = k_wave_base + r * kShelfKStride + lane_k;
        const float kr = gdn_wave32_shfl(kl, r * kShelfKStride + lane_k);
        const float4 s_new = make_float4(fmaf(g, s_reg[r].x, kr * delta.x),
                                         fmaf(g, s_reg[r].y, kr * delta.y),
                                         fmaf(g, s_reg[r].z, kr * delta.z),
                                         fmaf(g, s_reg[r].w, kr * delta.w));
        *reinterpret_cast<float4*>(state_base + (size_t) kk * row_stride) = s_new;
    }
}

// Shelf recurrence_decode.hip (norm_sigmoid_mul) port: 1 Wave32 per head, float4 global_load/store_b128,
// zero LDS, zero barriers.
template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(32, 8) gdn_step_out_norm_vec4_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y, int h_v) {
    const int head = blockIdx.x;
    const int t = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t base = ((size_t) t * h_v + head) * S;
    float4* const y4 = reinterpret_cast<float4*>(y + base);
    const float4 oc = y4[lane];
    const float ss = gdn_wave32_sum(oc.x * oc.x + oc.y * oc.y + oc.z * oc.z + oc.w * oc.w);
    const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
    const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z + base) + lane);
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gamma) + lane);
    auto gate_fn = [](float zz) -> float {
        if constexpr (SILU) return zz / (1.0f + __expf(-zz));
        else return 1.0f / (1.0f + __expf(-zz));
    };
    y4[lane] = make_float4(oc.x * scale * gv.x * gate_fn(zv.x),
                           oc.y * scale * gv.y * gate_fn(zv.y),
                           oc.z * scale * gv.z * gate_fn(zv.z),
                           oc.w * scale * gv.w * gate_fn(zv.w));
}

// Shelf decode_vec_verify_v32_t128 port: multi-row speculative verify / prefix-commit GDN batching.
// Loads recurrent state once into float4 s_reg[8], amortizing MALL/HBM state bandwidth by n_tok x.
__global__ void STRATA_GDN_LAUNCH_BOUNDS(kShelfThreads, 2) gdn_step_shelf_v32_t128_verify_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, int n_tok, int commit_rows) {
    __shared__ __align__(16) ShelfDecodeLds lds;
    const int vg = blockIdx.x & 3;
    const int head = blockIdx.x >> 2;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int lane_v4 = lane & (kShelfV4 - 1);
    const int lane_k = lane / kShelfV4;
    const int v0 = vg * kShelfVTile;
    const int k_wave_base = warp * kShelfRowsPerWave;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const size_t qk_row_stride = (size_t) h_k * S;
    const size_t v_row_stride = (size_t) h_v * S;

    float* const state_base = state + (size_t) head * S + v0 + lane_v4 * 4;
    const size_t row_stride = (size_t) h_v * S;

    float4 s_reg[kShelfReps];
#pragma unroll
    for (int r = 0; r < kShelfReps; ++r) {
        const int kk = k_wave_base + r * kShelfKStride + lane_k;
        s_reg[r] = *reinterpret_cast<const float4*>(state_base + (size_t) kk * row_stride);
    }

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int step = 0; step < n_tok; ++step) {
        if (step != 0) STRATA_HIP_LDS_BARRIER();

        const float kl = __ldg(k + (size_t) step * qk_row_stride + (size_t) qh * S + k_wave_base + lane);
        const float ql = __ldg(q + (size_t) step * qk_row_stride + (size_t) qh * S + k_wave_base + lane);
        const float kq_local = gdn_wave32_sum(kl * ql);

        float4 kv_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 sq_acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < kShelfReps; ++r) {
            const float4 sv = s_reg[r];
            const int src_lane = r * kShelfKStride + lane_k;
            const float kr = gdn_wave32_shfl(kl, src_lane);
            const float qr = gdn_wave32_shfl(ql, src_lane);
            kv_acc.x = fmaf(sv.x, kr, kv_acc.x);
            kv_acc.y = fmaf(sv.y, kr, kv_acc.y);
            kv_acc.z = fmaf(sv.z, kr, kv_acc.z);
            kv_acc.w = fmaf(sv.w, kr, kv_acc.w);
            sq_acc.x = fmaf(sv.x, qr, sq_acc.x);
            sq_acc.y = fmaf(sv.y, qr, sq_acc.y);
            sq_acc.z = fmaf(sv.z, qr, sq_acc.z);
            sq_acc.w = fmaf(sv.w, qr, sq_acc.w);
        }

        kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.x);
        kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.y);
        kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.z);
        kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(kv_acc.w);
        sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.x);
        sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.y);
        sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.z);
        sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<8>(sq_acc.w);

        kv_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.x);
        kv_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.y);
        kv_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.z);
        kv_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(kv_acc.w);
        sq_acc.x += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.x);
        sq_acc.y += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.y);
        sq_acc.z += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.z);
        sq_acc.w += strata::core::wave32_shfl_xor_f32_sum<16>(sq_acc.w);

        if (lane_k == 0) {
            lds.kv[warp][lane_v4] = kv_acc;
            lds.sq[warp][lane_v4] = sq_acc;
        }
        if (lane == 0) {
            lds.kq[warp] = kq_local;
        }
        STRATA_HIP_LDS_BARRIER();

        float4 kv_sum = lds.kv[0][lane_v4];
        float4 sq_sum = lds.sq[0][lane_v4];
        float kq_dot = lds.kq[0];
#pragma unroll
        for (int w = 1; w < kShelfWarps; ++w) {
            const float4 kvw = lds.kv[w][lane_v4];
            const float4 sqw = lds.sq[w][lane_v4];
            kv_sum.x += kvw.x; kv_sum.y += kvw.y; kv_sum.z += kvw.z; kv_sum.w += kvw.w;
            sq_sum.x += sqw.x; sq_sum.y += sqw.y; sq_sum.z += sqw.z; sq_sum.w += sqw.w;
            kq_dot += lds.kq[w];
        }

        const float g_raw = __expf(__ldg(gate + (size_t) step * h_v + head));
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        const float b = __ldg(beta + (size_t) step * h_v + head);
        const float4 vv = __ldg(reinterpret_cast<const float4*>(v + (size_t) step * v_row_stride + (size_t) head * S + v0) + lane_v4);
        const float4 delta = make_float4((vv.x - g * kv_sum.x) * b, (vv.y - g * kv_sum.y) * b,
                                         (vv.z - g * kv_sum.z) * b, (vv.w - g * kv_sum.w) * b);

        if (warp == 0 && lane_k == 0) {
            const float4 out4 = make_float4(fmaf(sq_sum.x, g, delta.x * kq_dot) * inv_sqrt_s,
                                            fmaf(sq_sum.y, g, delta.y * kq_dot) * inv_sqrt_s,
                                            fmaf(sq_sum.z, g, delta.z * kq_dot) * inv_sqrt_s,
                                            fmaf(sq_sum.w, g, delta.w * kq_dot) * inv_sqrt_s);
            reinterpret_cast<float4*>(y + (size_t) step * v_row_stride + (size_t) head * S + v0)[lane_v4] = out4;
        }

        const bool store_now = (commit_rows > 0) && (step == commit_rows - 1);
        if (step + 1 < n_tok || store_now) {
#pragma unroll
            for (int r = 0; r < kShelfReps; ++r) {
                const float kr = gdn_wave32_shfl(kl, r * kShelfKStride + lane_k);
                s_reg[r].x = fmaf(g, s_reg[r].x, kr * delta.x);
                s_reg[r].y = fmaf(g, s_reg[r].y, kr * delta.y);
                s_reg[r].z = fmaf(g, s_reg[r].z, kr * delta.z);
                s_reg[r].w = fmaf(g, s_reg[r].w, kr * delta.w);
                if (store_now) {
                    const int kk = k_wave_base + r * kShelfKStride + lane_k;
                    *reinterpret_cast<float4*>(state_base + (size_t) kk * row_stride) = s_reg[r];
                }
            }
        }
    }
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    const bool aligned16 = is_aligned_16(state) && is_aligned_16(v) && is_aligned_16(y) &&
                           is_aligned_16(z) && is_aligned_16(gamma);
    if (shelf_gdn_opt_enabled() && aligned16) {
        gdn_step_shelf_v32_t128_kernel<<<(unsigned) (h_v * 4), kShelfThreads, 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, y, h_k, h_v);
        gdn_step_out_norm_vec4_kernel<SILU><<<dim3((unsigned) h_v, 1u), 32, 0, (cudaStream_t) stream>>>(
            z, gamma, eps, y, h_v);
        check_cuda("fused_gdn_step_norm");
        return;
    }
    const bool step_split = env_eq1("STRATA_GDN_STEP_SPLIT");
    const bool use_vec2 = env_eq1("STRATA_GDN_STATE_VEC2") &&
                          (((reinterpret_cast<std::uintptr_t>(state) | reinterpret_cast<std::uintptr_t>(v) |
                             reinterpret_cast<std::uintptr_t>(y)) & 7u) == 0u);
    if (step_split) {
        if (use_vec2) {
            gdn_step_split2_vec2_kernel<<<dim3((unsigned) h_v, 2u), dim3(kSplitVec2Cols, RG), 0, (cudaStream_t) stream>>>(
                state, q, k, v, gate, beta, y, h_k, h_v);
        } else {
            gdn_step_split2_kernel<<<dim3((unsigned) h_v, 2u), dim3(kSplitCols, RG), 0, (cudaStream_t) stream>>>(
                state, q, k, v, gate, beta, y, h_k, h_v);
        }
        gdn_step_out_norm_128_kernel<SILU><<<dim3((unsigned) h_v, 1u), S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v);
    } else if (use_vec2) {
        gdn_step_norm_vec2_kernel<SILU><<<(unsigned) h_v, dim3(kVec2Cols, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        gdn_step_norm_kernel<SILU><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta,
                                                                                             z, gamma, eps, y, h_k, h_v);
    }
    check_cuda("fused_gdn_step_norm");
}

template <bool SILU>
void step_norm_verify_batch(float* state, const float* q, const float* k, const float* v, const float* gate,
                            const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                            int h_v, int n_tok, int commit_rows, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k ||
        n_tok <= 0 || commit_rows < 0 || commit_rows > n_tok) {
        std::fprintf(stderr, "fused_gdn_step_norm_verify_batch: invalid arguments\n");
        std::exit(1);
    }
    const bool aligned16 = is_aligned_16(state) && is_aligned_16(v) && is_aligned_16(y) &&
                           is_aligned_16(z) && is_aligned_16(gamma);
    if (shelf_gdn_opt_enabled() && aligned16) {
        gdn_step_shelf_v32_t128_verify_kernel<<<(unsigned) (h_v * 4), kShelfThreads, 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, y, h_k, h_v, n_tok, commit_rows);
        gdn_step_out_norm_vec4_kernel<SILU><<<dim3((unsigned) h_v, (unsigned) n_tok), 32, 0, (cudaStream_t) stream>>>(
            z, gamma, eps, y, h_v);
        check_cuda("fused_gdn_step_norm_verify_batch");
        return;
    }
    // Safe fallback when STRATA_SHELF_GDN_OPT=0 or pointers are unaligned: only commit_rows == n_tok supported directly.
    for (int t = 0; t < n_tok; ++t) {
        step_norm<SILU>(state, q + (size_t) t * h_k * S, k + (size_t) t * h_k * S, v + (size_t) t * h_v * S,
                        gate + (size_t) t * h_v, beta + (size_t) t * h_v, z + (size_t) t * h_v * S, gamma, eps,
                        y + (size_t) t * h_v * S, h_k, h_v, stream);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_verify_batch(float* state, const float* q, const float* k, const float* v, const float* gate,
                                      const float* beta, const float* z, const float* gamma, float eps, float* y,
                                      int h_k, int h_v, int n_tok, int commit_rows, void* stream) {
    step_norm_verify_batch<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, commit_rows, stream);
}

void fused_gdn_step_norm_verify_batch_silu(float* state, const float* q, const float* k, const float* v,
                                           const float* gate, const float* beta, const float* z, const float* gamma,
                                           float eps, float* y, int h_k, int h_v, int n_tok, int commit_rows,
                                           void* stream) {
    step_norm_verify_batch<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, commit_rows, stream);
}

}  // namespace strata::kernels
