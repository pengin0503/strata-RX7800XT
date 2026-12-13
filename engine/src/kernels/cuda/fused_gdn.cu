// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/gdn_replay_ssm.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#ifndef STRATA_HIP_LDS_BARRIER
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_HIP_LDS_BARRIER() asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory")
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
// WGP-safe LDS-only barrier for RX 7800 XT (gfx1101, ROCm 10.2): waits on lgkmcnt(0) without draining in-flight vmcnt.
#define STRATA_HIP_LDS_BARRIER()                                        \
    do {                                                                \
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
        __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));                 \
        __builtin_amdgcn_s_barrier();                                   \
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
    } while (0)
#else
#define STRATA_HIP_LDS_BARRIER() __syncthreads()
#endif
#endif

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

inline bool env_eq1(const char* name) {
    const char* e = std::getenv(name);
    return e != nullptr && e[0] == '1';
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
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, false));
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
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
    __shared__ float red_kv[RG][kGdnLdsStride];
    __shared__ float red_o[RG][kGdnLdsStride];
    __shared__ float wsum[S * RG / 32];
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
    __shared__ float part[S / 32];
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

__global__ void STRATA_GDN_LAUNCH_BOUNDS(256, 2) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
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

// Opt-in STRATA_GDN_AB_SMALLBLK=1 (Delta-KLD=0): 1 Wave32 per block (64 blocks for Qwen4 hv=32) saturating all 60 CUs on gfx1101.
__global__ void STRATA_GDN_LAUNCH_BOUNDS(32, 4) gdn_ab_smallblk_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                                       const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                                       const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                                       float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x, lane = threadIdx.x & 31;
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

}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    static const bool ab_smallblk = env_eq1("STRATA_GDN_AB_SMALLBLK");
    if (ab_smallblk) {
        gdn_ab_smallblk_kernel<<<(unsigned) (2 * h_v), 32, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                        beta, n_embd, h_v);
    } else {
        gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                         beta, n_embd, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e)); std::exit(1); }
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
    __shared__ float red_kv[RG][kSplitLdsStride];
    __shared__ float red_o[RG][kSplitLdsStride];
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
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y) {
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x, col = threadIdx.x;
    const size_t idx = (size_t) head * S + col;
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
    __shared__ float red_kv[2][kVec2PlaneStride];
    __shared__ float red_o[2][kVec2PlaneStride];
    __shared__ float wsum[S / 32];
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
    __shared__ float red_kv[2][RG][kSplitVec2LdsStride];
    __shared__ float red_o[2][RG][kSplitVec2LdsStride];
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

namespace {
bool gdn_step_split_enabled() {
    static const bool v = env_eq1("STRATA_GDN_STEP_SPLIT");
    return v;
}

bool gdn_state_vec2_enabled() {
    static const bool v = env_eq1("STRATA_GDN_STATE_VEC2");
    return v;
}

template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    const bool step_split = gdn_step_split_enabled();
    const bool state_vec2 = gdn_state_vec2_enabled();
    const bool use_vec2 = state_vec2 &&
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
        gdn_step_out_norm_128_kernel<SILU><<<(unsigned) h_v, S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y);
    } else if (use_vec2) {
        gdn_step_norm_vec2_kernel<SILU><<<(unsigned) h_v, dim3(kVec2Cols, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v);
    } else {
        gdn_step_norm_kernel<SILU><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta,
                                                                                             z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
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


// ============================================================================================================
// Wave AA (AA-8): Strictly opt-in STRATA_GDN_VGPR_VERIFY=1 (default OFF, Delta-KLD = 0.0 when unset).
// RDNA3 Wave32 multi-token (N = 2..8) VGPR-resident GDN recurrence (inspired by exllamav3-rocm & llama.cpp#33868):
// Keeps each lane's 32-element state slice in VGPRs across all N drafted tokens instead of round-tripping the
// ~3 MiB/layer state to VRAM per token, with dynamic num_warps tuned for RX 7800 XT's 60 CUs and FP32 gates/decay.
// ============================================================================================================
namespace {

constexpr int kRx7800XtCUs = 60;

bool gdn_vgpr_verify_enabled() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_GDN_VGPR_VERIFY");
        return e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    return on;
}

// Choose column split factor in {1, 2, 4} (dynamic num_warps in {16, 8, 4} Wave32s/block) so gridDim.x * gridDim.y
// saturates RX 7800 XT's 60 CUs while keeping each lane's state slice fixed at RPG = 32 VGPRs.
int gdn_vgpr_choose_split(int h_v) noexcept {
    if (h_v * 2 < kRx7800XtCUs) return 4;   // h_v <= 29 -> 4 blocks/head, 32 cols/block, 4 Wave32s/block (128 threads)
    if (h_v < kRx7800XtCUs) return 2;       // h_v 30..59 (e.g. 32/48) -> 2 blocks/head, 64 cols/block, 8 Wave32s/block (256 threads)
    return 1;                               // h_v >= 60 -> 1 block/head, 128 cols/block, 16 Wave32s/block (512 threads)
}

template <int COLS, bool WRITE_STATE>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(COLS * RG, 2) gdn_vgpr_verify_multi_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, int n_tok) {
    constexpr int kLdsStride = COLS + 1;  // odd stride (33, 65, or 129 dwords): gcd(kLdsStride, 32) == 1, 0 LDS bank conflicts
    static_assert((S % COLS) == 0, "COLS must divide S");
    static_assert((kLdsStride & 1) == 1, "kLdsStride must be odd for Wave32 bank-conflict-free LDS");
    alignas(16) __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][kLdsStride];
    __shared__ float red_o[RG][kLdsStride];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) <= kGfx1101MaxLdsBytes,
                  "gdn_vgpr_verify_multi_kernel LDS exceeds gfx1101 64 KB/CU");

    const int head = blockIdx.x;
    const int lc = threadIdx.x;                     // 0..COLS-1
    const int col = blockIdx.y * COLS + lc;         // 0..S-1
    const int rg = threadIdx.y;                     // 0..RG-1
    const int tid = rg * COLS + lc;                 // 0..COLS*RG-1
    const int qh = STRATA_GDN_QH(head, h_k, h_v);

    // Load this lane's RPG = 32 state elements from VRAM ONCE into VGPRs.
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    const size_t qk_tok_stride = (size_t) h_k * S;
    const size_t v_tok_stride = (size_t) h_v * S;
    const float inv_sqrt_s = rsqrtf((float) S);

    for (int t = 0; t < n_tok; ++t) {
        if (tid < (S >> 2)) {
            const size_t qk_base = (size_t) t * qk_tok_stride + (size_t) qh * S;
            reinterpret_cast<float4*>(sk)[tid] = __ldg(reinterpret_cast<const float4*>(k + qk_base) + tid);
            reinterpret_cast<float4*>(sq)[tid] = __ldg(reinterpret_cast<const float4*>(q + qk_base) + tid);
        }
        STRATA_HIP_LDS_BARRIER();

        // Mandatory FP32 log-decay and beta for Delta-KLD = 0.0.
        const size_t gb_off = (size_t) t * h_v + head;
        const float g_raw = __expf(gate[gb_off]);
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        const float b = beta[gb_off];

        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red_kv[rg][lc] = kv;
        STRATA_HIP_LDS_BARRIER();

        const float kv_col = red_kv[0][lc] + red_kv[1][lc] + red_kv[2][lc] + red_kv[3][lc];
        const size_t vy_off = (size_t) t * v_tok_stride + (size_t) head * S + col;
        const float delta = (v[vy_off] - g * kv_col) * b;

        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][lc] = o;
        STRATA_HIP_LDS_BARRIER();

        if (rg == 0) {
            y[vy_off] = (red_o[0][lc] + red_o[1][lc] + red_o[2][lc] + red_o[3][lc]) * inv_sqrt_s;
        }
        if (t + 1 < n_tok) STRATA_HIP_LDS_BARRIER();
    }

    // Write VGPR-resident state back to VRAM at most ONCE (or 0 times for ReplaySSM output-only verify).
    if constexpr (WRITE_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
}

template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(S, 4) gdn_step_out_norm_128_multi_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y, int h_v) {
    __shared__ float wsum[S / 32];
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

template <bool SILU>
bool vgpr_verify_multi_impl(float* state, const float* q, const float* k, const float* v, const float* gate,
                            const float* beta, const float* z, const float* gamma, float eps, float* y,
                            int h_k, int h_v, int n_tok, bool write_state, void* stream) {
    if (!gdn_vgpr_verify_enabled()) return false;
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y ||
        h_k <= 0 || h_v <= 0 || (h_v % h_k) != 0 || n_tok < 2 || n_tok > kGdnReplayMaxSpecN) {
        return false;
    }
    const int split = gdn_vgpr_choose_split(h_v);
    cudaStream_t cs = (cudaStream_t) stream;
    if (write_state) {
        if (split == 4) {
            gdn_vgpr_verify_multi_kernel<S / 4, true><<<dim3((unsigned) h_v, 4u), dim3(S / 4, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        } else if (split == 2) {
            gdn_vgpr_verify_multi_kernel<S / 2, true><<<dim3((unsigned) h_v, 2u), dim3(S / 2, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        } else {
            gdn_vgpr_verify_multi_kernel<S, true><<<dim3((unsigned) h_v, 1u), dim3(S, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        }
    } else {
        if (split == 4) {
            gdn_vgpr_verify_multi_kernel<S / 4, false><<<dim3((unsigned) h_v, 4u), dim3(S / 4, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        } else if (split == 2) {
            gdn_vgpr_verify_multi_kernel<S / 2, false><<<dim3((unsigned) h_v, 2u), dim3(S / 2, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        } else {
            gdn_vgpr_verify_multi_kernel<S, false><<<dim3((unsigned) h_v, 1u), dim3(S, RG), 0, cs>>>(
                state, q, k, v, gate, beta, y, h_k, h_v, n_tok);
        }
    }
    gdn_step_out_norm_128_multi_kernel<SILU><<<dim3((unsigned) h_v, (unsigned) n_tok), S, 0, cs>>>(
        z, gamma, eps, y, h_v);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_vgpr_verify_multi: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

bool fused_gdn_vgpr_verify_multi(float* state, const float* q, const float* k, const float* v, const float* gate,
                                 const float* beta, const float* z, const float* gamma, float eps, float* y,
                                 int h_k, int h_v, int n_tok, bool write_state, void* stream) {
    return vgpr_verify_multi_impl<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, write_state,
                                         stream);
}

bool fused_gdn_vgpr_verify_multi_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                                      const float* beta, const float* z, const float* gamma, float eps, float* y,
                                      int h_k, int h_v, int n_tok, bool write_state, void* stream) {
    return vgpr_verify_multi_impl<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, write_state,
                                        stream);
}

}  // namespace strata::kernels
