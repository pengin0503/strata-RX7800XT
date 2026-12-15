// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/kernels/gdn_replay_ssm.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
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

inline int env_tristate_strtol(const char* name) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return -1;
    char* end = nullptr;
    const long parsed = std::strtol(e, &end, 10);
    if (end == e) return -1;
    return parsed != 0L ? 1 : 0;
}

// Lock-free atomic env parser for STRATA_GFX11_GDN_ZERO_COPY (default ON on gfx1101, OFF elsewhere).
inline bool gdn_gfx11_zero_copy_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -1) {
        const int parsed = env_tristate_strtol("STRATA_GFX11_GDN_ZERO_COPY");
        if (parsed != -1) {
            v = parsed;
        } else {
#if defined(__gfx1101__) || (defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906))
            v = 1;
#else
            v = 0;
#endif
        }
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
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
// Uses native RDNA3 DPP + permlanex16 (zero LDS traffic, bound_ctrl=true) on gfx1101,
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

__device__ __forceinline__ bool gdn_is_qk_history_owner(int head, int qh, int h_k, int h_v) {
#if defined(STRATA_GDN_PAIR_GROUPED)
    return head == qh * (h_v / h_k);
#else
    (void) h_k;
    (void) h_v;
    return head == qh;
#endif
}

__device__ __forceinline__ float gdn_conv4_silu_step(const float* __restrict__ hist_in, float* __restrict__ hist_out,
                                                     bool write_hist, const float* __restrict__ qkv,
                                                     const float* __restrict__ conv_w, int ch) {
    const size_t hbase = (size_t) ch * 3;
    const float v0 = __ldg(hist_in + hbase);
    const float v1 = __ldg(hist_in + hbase + 1);
    const float v2 = __ldg(hist_in + hbase + 2);
    const float x = __ldg(qkv + ch);
    const float4 wv = __ldg(reinterpret_cast<const float4*>(conv_w) + ch);
    const float sum = v0 * wv.x + v1 * wv.y + v2 * wv.z + x * wv.w;
    if (write_hist) {
        hist_out[hbase] = v1;
        hist_out[hbase + 1] = v2;
        hist_out[hbase + 2] = x;
    }
    return sum / (1.0f + __expf(-sum));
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

// Opt-in STRATA_GDN_AB_SMALLBLK=1 (default ON under STRATA_GFX11_GDN_ZERO_COPY, Delta-KLD=0):
// 1 Wave32 per block (64 blocks for Qwen4 hv=32) saturating all 60 CUs on gfx1101.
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

bool fused_gdn_gfx11_zero_copy_enabled() {
    return gdn_gfx11_zero_copy_env();
}

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    check_cuda("fused_gdn_conv_l2");
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    const int smallblk_override = env_tristate_strtol("STRATA_GDN_AB_SMALLBLK");
    const bool use_smallblk = smallblk_override != -1 ? (smallblk_override != 0) : gdn_gfx11_zero_copy_env();
    if (use_smallblk) {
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

// Opt-in STRATA_GDN_STATE_VEC2=1 (default ON under STRATA_GFX11_GDN_ZERO_COPY, Wave T8, Delta-KLD=0.0):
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

// gfx1101 Wave32 Fused Single-Token GDN Decode:
// Fuses 4-tap causal Conv1D + SiLU + Q/K L2 Norm + Gate/Beta Recurrence + Output RMSNorm + Sigmoid/SiLU Gate
// in ONE kernel launch with zero-copy ring-indexed `state_in -> state_out` and `history_in -> history_out`.
template <bool SILU, bool VEC2_STATE>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(kVec2Cols * RG, 2) gdn_decode_wave32_fused_kernel(
    const float* __restrict__ state_in, float* __restrict__ state_out,
    const float* __restrict__ history_in, float* __restrict__ history_out,
    const float* __restrict__ qkv, const float* __restrict__ conv_w,
    const float* __restrict__ gate, const float* __restrict__ beta,
    const float* __restrict__ z, const float* __restrict__ gamma,
    float conv_eps, float norm_eps, float* __restrict__ y, int h_k, int h_v) {
    __shared__ __align__(16) float sk[S];
    __shared__ __align__(16) float sq[S];
    __shared__ __align__(16) float sv[S];
    __shared__ __align__(16) float red_kv[2][kVec2PlaneStride];
    __shared__ __align__(16) float red_o[2][kVec2PlaneStride];
    __shared__ __align__(16) float wsum_q[S / 32];
    __shared__ __align__(16) float wsum_k[S / 32];
    __shared__ __align__(16) float wsum_o[S / 32];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(sv) + sizeof(red_kv) + sizeof(red_o) +
                      sizeof(wsum_q) + sizeof(wsum_k) + sizeof(wsum_o) <= kGfx1101MaxLdsBytes,
                  "gdn_decode_wave32_fused_kernel LDS exceeds gfx1101 64 KB/CU");

    const int head = blockIdx.x;
    const int col2 = threadIdx.x;  // 0..63 (cols 2*col2, 2*col2+1)
    const int rg = threadIdx.y;    // 0..3
    const int tid = rg * kVec2Cols + col2;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);

    // Phase 1: Fused 4-tap Conv1D + SiLU for Q, K, V + partial Wave32 L2 sums (threads 0..127 = 4 uniform Wave32s).
    float q_raw = 0.0f, k_raw = 0.0f;
    if (tid < S) {
        const bool qk_owner = gdn_is_qk_history_owner(head, qh, h_k, h_v);
        const int q_ch = qh * S + tid;
        const int k_ch = (h_k + qh) * S + tid;
        const int v_ch = (2 * h_k + head) * S + tid;
        q_raw = gdn_conv4_silu_step(history_in, history_out, qk_owner, qkv, conv_w, q_ch);
        k_raw = gdn_conv4_silu_step(history_in, history_out, qk_owner, qkv, conv_w, k_ch);
        sv[tid] = gdn_conv4_silu_step(history_in, history_out, true, qkv, conv_w, v_ch);
        const float q_sq = gdn_wave32_sum(q_raw * q_raw);
        const float k_sq = gdn_wave32_sum(k_raw * k_raw);
        if ((tid & 31) == 0) {
            wsum_q[tid >> 5] = q_sq;
            wsum_k[tid >> 5] = k_sq;
        }
    }

    // Overlap state_in global loads with Conv1D/L2 reduction before the workgroup barrier.
    float s0[RPG], s1[RPG];
    const size_t head_base = ((size_t) (rg * RPG) * h_v + head) * S;
    const size_t row_stride = (size_t) h_v * S;
    const size_t row_stride2 = (size_t) h_v * kVec2Cols;
    if constexpr (VEC2_STATE) {
        const uint2* in2 = reinterpret_cast<const uint2*>(state_in + head_base) + col2;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            const uint2 raw = __ldg(in2 + r * row_stride2);
            s0[r] = __uint_as_float(raw.x);
            s1[r] = __uint_as_float(raw.y);
        }
    } else {
        const float* in1 = state_in + head_base + 2 * col2;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s0[r] = __ldg(in1 + r * row_stride);
            s1[r] = __ldg(in1 + r * row_stride + 1);
        }
    }
    STRATA_HIP_LDS_BARRIER();

    // Finish Q/K L2 normalization into LDS.
    if (tid < S) {
        const float q_ss = wsum_q[0] + wsum_q[1] + wsum_q[2] + wsum_q[3];
        const float k_ss = wsum_k[0] + wsum_k[1] + wsum_k[2] + wsum_k[3];
        const float q_den = fmaxf(q_ss + conv_eps, kGdnSubnormalFloor);
        const float k_den = fmaxf(k_ss + conv_eps, kGdnSubnormalFloor);
        sq[tid] = q_raw * (isfinite(q_den) ? rsqrtf(q_den) : 0.0f);
        sk[tid] = k_raw * (isfinite(k_den) ? rsqrtf(k_den) : 0.0f);
    }
    STRATA_HIP_LDS_BARRIER();

    // Phase 2: Gate + Beta GDN Recurrence (zero-copy state_in -> state_out).
    const float g_raw = __expf(__ldg(gate + head));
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
    const float b = __ldg(beta + head);
    const float delta0 = (sv[2 * col2] - g * kv_col0) * b;
    const float delta1 = (sv[2 * col2 + 1] - g * kv_col1) * b;
    float o0 = 0.0f, o1 = 0.0f;
    if constexpr (VEC2_STATE) {
        uint2* out2 = reinterpret_cast<uint2*>(state_out + head_base) + col2;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            const float kr = sk[rg * RPG + r];
            const float qr = sq[rg * RPG + r];
            s0[r] = fmaf(g, s0[r], kr * delta0);
            s1[r] = fmaf(g, s1[r], kr * delta1);
            o0 = fmaf(s0[r], qr, o0);
            o1 = fmaf(s1[r], qr, o1);
            out2[r * row_stride2] = make_uint2(__float_as_uint(s0[r]), __float_as_uint(s1[r]));
        }
    } else {
        float* out1 = state_out + head_base + 2 * col2;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            const float kr = sk[rg * RPG + r];
            const float qr = sq[rg * RPG + r];
            s0[r] = fmaf(g, s0[r], kr * delta0);
            s1[r] = fmaf(g, s1[r], kr * delta1);
            o0 = fmaf(s0[r], qr, o0);
            o1 = fmaf(s1[r], qr, o1);
            out1[r * row_stride] = s0[r];
            out1[r * row_stride + 1] = s1[r];
        }
    }
    red_o[0][rg * kVec2LdsStride + col2] = o0;
    red_o[1][rg * kVec2LdsStride + col2] = o1;
    STRATA_HIP_LDS_BARRIER();

    // Phase 3: Output RMSNorm + Gamma + Sigmoid/SiLU(z) gate.
    float oc = 0.0f;
    if (tid < S) {
        const int plane = tid & 1;
        const int c_half = tid >> 1;
        oc = (red_o[plane][0 * kVec2LdsStride + c_half] + red_o[plane][1 * kVec2LdsStride + c_half] +
              red_o[plane][2 * kVec2LdsStride + c_half] + red_o[plane][3 * kVec2LdsStride + c_half]) *
             rsqrtf((float) S);
        const float sq_part = gdn_wave32_sum(oc * oc);
        if ((tid & 31) == 0) wsum_o[tid >> 5] = sq_part;
    }
    STRATA_HIP_LDS_BARRIER();

    if (tid < S) {
        const float ss = wsum_o[0] + wsum_o[1] + wsum_o[2] + wsum_o[3];
        const float denom = fmaxf(ss / (float) S + norm_eps, kGdnSubnormalFloor);
        const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        const size_t idx = (size_t) head * S + tid;
        const float zz = __ldg(z + idx);
        const float gam = __ldg(gamma + tid);
        if constexpr (SILU) y[idx] = oc * scale * gam * (zz / (1.0f + __expf(-zz)));
        else y[idx] = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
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

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    const bool step_split = env_eq1("STRATA_GDN_STEP_SPLIT");
    const int vec2_override = env_tristate_strtol("STRATA_GDN_STATE_VEC2");
    const bool want_vec2 = vec2_override != -1 ? (vec2_override != 0) : gdn_gfx11_zero_copy_env();
    const bool use_vec2 = want_vec2 &&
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
void decode_wave32_impl(const float* state_in, float* state_out, const float* history_in, float* history_out,
                        const float* qkv, const float* conv_w, const float* gate, const float* beta,
                        const float* z, const float* gamma, float conv_eps, float norm_eps, float* y,
                        int h_k, int h_v, void* stream) {
    if (!state_in || !state_out || !history_in || !history_out || !qkv || !conv_w || !gate || !beta ||
        !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k != 0 ||
        (history_in == history_out && h_v != h_k)) {
        std::fprintf(stderr, "fused_gdn_decode_wave32: invalid arguments\n");
        std::exit(1);
    }
    const bool vec2_aligned =
        (((reinterpret_cast<std::uintptr_t>(state_in) | reinterpret_cast<std::uintptr_t>(state_out)) & 7u) == 0u);
    const dim3 grid((unsigned) h_v);
    const dim3 block(kVec2Cols, RG);
    if (vec2_aligned) {
        gdn_decode_wave32_fused_kernel<SILU, true><<<grid, block, 0, (cudaStream_t) stream>>>(
            state_in, state_out, history_in, history_out, qkv, conv_w, gate, beta, z, gamma, conv_eps, norm_eps, y, h_k, h_v);
    } else {
        gdn_decode_wave32_fused_kernel<SILU, false><<<grid, block, 0, (cudaStream_t) stream>>>(
            state_in, state_out, history_in, history_out, qkv, conv_w, gate, beta, z, gamma, conv_eps, norm_eps, y, h_k, h_v);
    }
    check_cuda("fused_gdn_decode_wave32");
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

void fused_gdn_decode_wave32(const float* state_in, float* state_out, const float* history_in, float* history_out,
                             const float* qkv, const float* conv_w, const float* gate, const float* beta,
                             const float* z, const float* gamma, float conv_eps, float norm_eps, float* y,
                             int h_k, int h_v, void* stream) {
    decode_wave32_impl<false>(state_in, state_out, history_in, history_out, qkv, conv_w, gate, beta, z, gamma,
                              conv_eps, norm_eps, y, h_k, h_v, stream);
}

void fused_gdn_decode_wave32_silu(const float* state_in, float* state_out, const float* history_in, float* history_out,
                                  const float* qkv, const float* conv_w, const float* gate, const float* beta,
                                  const float* z, const float* gamma, float conv_eps, float norm_eps, float* y,
                                  int h_k, int h_v, void* stream) {
    decode_wave32_impl<true>(state_in, state_out, history_in, history_out, qkv, conv_w, gate, beta, z, gamma,
                             conv_eps, norm_eps, y, h_k, h_v, stream);
}

// ============================================================================================================
// Wave AA (AA-8): Strictly opt-in STRATA_GDN_VGPR_VERIFY=1 (default OFF, Delta-KLD = 0.0 when unset).

}  // namespace strata::kernels
