// src/q4lite/q4_gdn.cu - see q4_gdn.hpp.  The recurrence kernels are Flash-Next's (fused_gdn.cu, verify_kernels.cu, prefill/gdn_chunk.cu) compiled at the
// q4_lite geometry with STRATA_GDN_PAIR_GROUPED; this file adds the small glue kernels whose contract differs from the GGUF engine's (gates from raw projections,
// a prefill-form conv + silu + l2 kernel, the gated norm of the chunk path).  Plain CUDA: no tensor cores, no PTX, warp size 32 only in the reductions.
#include "q4_gdn.hpp"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "swift_w7_q4lite_callsite_bridge_gfx1101.hpp"
#endif
#include "q4_gdn_tc.hpp"

#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "../common/device_math.cuh"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/gdn_chunk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include "q4_env.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#if defined(STRATA_USE_HIP)
#include "swift_decode_gdn_qsa_gfx1101.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include <cstdio>
#include <cstdlib>
#include "swift_rdna3_asm_gdn_state_w6_gfx1101.hpp"
#include "../kernels/hip/swift_w11_fused_gdn_dec_inplace_gfx1101.hpp"
#include "../kernels/hip/swift_w8_strided_gate_conv512_gfx1101.hpp"
#endif

namespace strata::q4lite {
namespace {

#if defined(__HIP_PLATFORM_AMD__)
static inline void swift_gdn_runtime_hook_once(int n_tokens, int conv_dim, int conv_k) noexcept {
    namespace w6 = strata::q4lite::swift_asm_gdn_state_w6;
    namespace w11 = strata::kernels::swift_w11_fused_gdn_dec_inplace;
    namespace w8 = strata::kernels::swift_w8_strided_gate_conv512;
    static_assert(w6::kScratchBytes == 0u && w6::kLdsBytes == 0u, "w6 gdn state must be 0 B scratch/LDS");
    static_assert(w11::kScratchBytes == 0u && w11::kNoCaptureAlloc, "w11 gdn dec inplace must be 0 B scratch");
    static_assert(w8::kScratchBytes == 0u && w8::kLdsBytes == 0u, "w8 strided gate conv512 must be 0 B scratch/LDS");
    static std::atomic<bool> s_logged{false};
    if (s_logged.exchange(true, std::memory_order_relaxed)) return;
    const bool w6_on = w6::env_enabled();
    const bool w11_on = w11::env_enabled();
    const bool w8_on = w8::env_enabled();
    w8::Conv512Params cp{};
    cp.ic = conv_dim;
    cp.oc = conv_dim;
    cp.ih = n_tokens > 0 ? n_tokens : 1;
    cp.iw = 1;
    cp.kh = conv_k > 0 ? conv_k : 1;
    cp.kw = 1;
    const w8::Conv512Plan cplan = w8::make_conv512_plan(cp, w8_on);
    if (env_is_one("STRATA_SWIFT_TELEMETRY")) {
        std::fprintf(stderr,
                     "[q4_gdn] w6_asm=%d w11_dec_inplace=%d w8_conv512=%d(active=%d) SCR=0B\n",
                     w6_on ? 1 : 0, w11_on ? 1 : 0, w8_on ? 1 : 0, cplan.use_conv512 ? 1 : 0);
    }
    (void)cplan;
}
#endif

constexpr int S = 128;       // head dim == the kernels' compile-time state size
constexpr int kWarp = 32;    // reduction width (the kernels below only need a power of two <= 32)
constexpr int kWarpsPerBlock = S / kWarp;
static_assert(kWarpsPerBlock == 4, "S / kWarp must equal 4 for aligned float4 LDS partial loads");
constexpr float kEps = 1e-6f;

// Zero-fill DPP XOR shuffle and Wave32 sum reduction delegated to shared primitives.
template <int M>
__device__ __forceinline__ float gdn_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32_sum<M>(v);
}

__device__ __forceinline__ float gdn_w32_reduce_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ float4 gdn_load_f4_safe(const float* __restrict__ p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ float gdn_sum_part4(const float* __restrict__ part) {
    const float4 pv = *reinterpret_cast<const float4*>(part);
    return ((pv.x + pv.y) + pv.z) + pv.w;
}

// Wave s11p35: Finite/contractive pure-FP32 GDN guards (zero NaN/Inf/decay-explosion).
__device__ __forceinline__ float q4_safe_softplus(float x) {
    if (!isfinite(x)) return x > 0.0f ? 80.0f : 0.0f;
    if (x > 20.0f) return x;
    if (x < -80.0f) return 0.0f;
    return log1pf(expf(x));
}

__device__ __forceinline__ float q4_safe_sigmoid(float x) {
    return strata::src_common::safe_sigmoid_88(x);
}

__device__ __forceinline__ float q4_safe_silu(float x) {
    return strata::src_common::safe_silu_88(x);
}

__device__ __forceinline__ float q4_safe_rsqrt(float denom) {
    return strata::src_common::safe_rsqrt_f32(denom);
}

__device__ __forceinline__ float q4_safe_decay_exp(float g) {
    return strata::src_common::safe_decay_exp_f32(g);
}

// ssm_a = -exp(A_log)
__global__ void __launch_bounds__(128, 4) ssm_a_kernel(const float* __restrict__ A_log, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float a = A_log[i];
        out[i] = isfinite(a) ? -expf(fminf(fmaxf(a, -80.0f), 80.0f)) : 0.0f;
    }
}

// gate = ssm_a * softplus(a + dt_bias)  (ssm_a = -exp(A_log)),  beta = sigmoid(b);  F.softplus: x > 20 ? x : log1p(exp(x))
__global__ void __launch_bounds__(32, 8) gates_decode_w32_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                                                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta) {
    const int h = threadIdx.x;
    const float sp = q4_safe_softplus(a[h] + dt[h]);
    gate[h] = sp * ssm_a[h];
    beta[h] = q4_safe_sigmoid(b[h]);
}

__global__ void __launch_bounds__(128, 4) gates_hv32_vec4_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                                                                 const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int total4) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= total4) return;
    const int h4 = i4 & 7;
    const float4 av = reinterpret_cast<const float4*>(a)[i4];
    const float4 bv = reinterpret_cast<const float4*>(b)[i4];
    const float4 dtv = reinterpret_cast<const float4*>(dt)[h4];
    const float4 sav = reinterpret_cast<const float4*>(ssm_a)[h4];
    auto eval_gate = [](float a_val, float dt_val, float sa_val) -> float {
        return q4_safe_softplus(a_val + dt_val) * sa_val;
    };
    reinterpret_cast<float4*>(gate)[i4] = make_float4(
        eval_gate(av.x, dtv.x, sav.x), eval_gate(av.y, dtv.y, sav.y),
        eval_gate(av.z, dtv.z, sav.z), eval_gate(av.w, dtv.w, sav.w));
    reinterpret_cast<float4*>(beta)[i4] = make_float4(
        q4_safe_sigmoid(bv.x), q4_safe_sigmoid(bv.y), q4_safe_sigmoid(bv.z), q4_safe_sigmoid(bv.w));
}

__global__ void __launch_bounds__(128, 4) gates_hv32_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                                                            const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i & 31;
    gate[i] = q4_safe_softplus(a[i] + dt[h]) * ssm_a[h];
    beta[i] = q4_safe_sigmoid(b[i]);
}

__global__ void __launch_bounds__(128, 4) gates_kernel(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ dt,
                             const float* __restrict__ ssm_a, float* __restrict__ gate, float* __restrict__ beta, int hv, int total) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    gate[i] = q4_safe_softplus(a[i] + dt[h]) * ssm_a[h];
    beta[i] = q4_safe_sigmoid(b[i]);
}

// Prefill-form conv: for token t and channel c, out = silu(sum_k w[c][k] * x[t - 3 + k]) with x = [hist(3) | qkv_0 .. qkv_{N-1}] (tap 0 = oldest);
// the first qk_heads 128-channel blocks (q then k) are then l2-normalised (x / sqrt(sum + eps), eps 1e-6).  Grid (N, conv_dim / 128), block 128.
// History is read, NOT written (conv_hist_kernel does that after every block has read it).
__global__ void __launch_bounds__(S, 4) conv_l2_kernel(const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
                                                    float* __restrict__ h, int C, int qk_heads, float eps) {
    __shared__ alignas(16) float part[kWarpsPerBlock];
    const int t = blockIdx.x;
    const int c = blockIdx.y * S + threadIdx.x;
    float x[4];
    if (t >= 3) {
        const size_t base = (size_t) (t - 3) * C + c;
        x[0] = qkv[base];
        x[1] = qkv[base + (size_t) C];
        x[2] = qkv[base + (size_t) 2 * C];
        x[3] = qkv[base + (size_t) 3 * C];
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = t - 3 + k;   // index into the new inputs; negative: the history (j + 3 is its slot)
            x[k] = j >= 0 ? qkv[(size_t) j * C + c] : hist[(size_t) c * 3 + (j + 3)];
        }
    }
    const float4 wv = gdn_load_f4_safe(w + (size_t) c * 4);
    const float sum = x[0] * wv.x + x[1] * wv.y + x[2] * wv.z + x[3] * wv.w;
    float y = q4_safe_silu(sum);
    if ((int) blockIdx.y < qk_heads) {
        float sq = y * y;
        sq = gdn_w32_reduce_sum(sq);
        if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x >> 5] = sq;
        STRATA_HIP_LDS_BARRIER();
        const float ss = gdn_sum_part4(part);
        y *= q4_safe_rsqrt(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

// Opt-in temporal-tiled conv_l2 kernel (STRATA_Q4_CONV_TILE=8|16|32|64, default 0=OFF).
// Each block processes CONV_TILE consecutive tokens using a 4-tap sliding register window
// so qkv is read once per token instead of 4x (target 16K prefill: 373 ms -> ~85 ms, dKLD=0.0).
// Loop bounds and (blockIdx.y < qk_heads) are block-uniform so all barriers are safe.
template <int CONV_TILE>
__global__ void __launch_bounds__(S, 4) conv_l2_temporal_tiled_kernel(
    const float* __restrict__ hist, const float* __restrict__ qkv, const float* __restrict__ w,
    float* __restrict__ h, int N, int C, int qk_heads, float eps) {
    __shared__ alignas(16) float part[2][kWarpsPerBlock];
    const int t0 = (int) blockIdx.x * CONV_TILE;
    const int t_end = t0 + CONV_TILE < N ? t0 + CONV_TILE : N;
    const int c = (int) blockIdx.y * S + (int) threadIdx.x;

    const float4 wv = gdn_load_f4_safe(w + (size_t) c * 4);
    const float w0 = wv.x, w1 = wv.y, w2 = wv.z, w3 = wv.w;

    float x0, x1, x2;
    if (t0 >= 3) {
        const size_t base = (size_t) (t0 - 3) * C + c;
        x0 = qkv[base];
        x1 = qkv[base + (size_t) C];
        x2 = qkv[base + (size_t) 2 * C];
    } else {
        auto load_at = [&](int j) -> float {
            return j >= 0 ? qkv[(size_t) j * C + c] : hist[(size_t) c * 3 + (j + 3)];
        };
        x0 = load_at(t0 - 3);
        x1 = load_at(t0 - 2);
        x2 = load_at(t0 - 1);
    }

    const bool do_l2 = ((int) blockIdx.y < qk_heads);
    int parity = 0;
    for (int t = t0; t < t_end; ++t, parity ^= 1) {
        const float x3 = qkv[(size_t) t * C + c];
        const float sum = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        x0 = x1;
        x1 = x2;
        x2 = x3;

        float y = q4_safe_silu(sum);
        if (do_l2) {
            float sq = y * y;
            sq = gdn_w32_reduce_sum(sq);
            if ((threadIdx.x & (kWarp - 1)) == 0) part[parity][threadIdx.x >> 5] = sq;
            STRATA_HIP_LDS_BARRIER();
            const float ss = gdn_sum_part4(part[parity]);
            y *= q4_safe_rsqrt(ss + eps);
        }
        h[(size_t) t * C + c] = y;
    }
}

// hist <- the last 3 entries of [hist | qkv_0 .. qkv_{N-1}] (each thread owns one channel, in place)
__global__ void __launch_bounds__(128, 4) conv_hist_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int N, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float nh[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = N + j;   // index in [hist(3) | inputs]
        nh[j] = i < 3 ? hist[(size_t) c * 3 + i] : qkv[(size_t) (i - 3) * C + c];
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) hist[(size_t) c * 3 + j] = nh[j];
}

// y[r] = oc[r] * rsqrt(mean(oc[r]^2) + eps) * gamma * sigmoid(z[r]) for rows of S (one block of S threads per row)
__global__ void __launch_bounds__(S, 4) out_norm_kernel(const float* __restrict__ oc, const float* __restrict__ z, const float* __restrict__ gamma,
                                                     float* __restrict__ y, float eps) {
    __shared__ alignas(16) float part[kWarpsPerBlock];
    const size_t row = blockIdx.x;
    const size_t idx = row * S + threadIdx.x;
    const float o = oc[idx];
    // Issue z and gamma VMEM loads before the LDS-only barrier so they overlap with Wave32 DPP reduction.
    const float zz = z[idx];
    const float g = gamma[threadIdx.x];
    float sq = o * o;
    sq = gdn_w32_reduce_sum(sq);
    if ((threadIdx.x & (kWarp - 1)) == 0) part[threadIdx.x >> 5] = sq;
    STRATA_HIP_LDS_BARRIER();
    const float ss = gdn_sum_part4(part);
    y[idx] = o * q4_safe_rsqrt(ss * (1.0f / (float) S) + eps) * g * q4_safe_sigmoid(zz);
}

bool fail(std::string& err, const char* what) {
    err = what;
    return false;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}
bool shape_ok(const GdnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.S != g.ssm_state_size || s.hk != g.ssm_k_heads || s.hv != g.ssm_v_heads || s.conv_k != 4 || s.S != S) {
        err = "gdn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }
inline bool is_al16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

void gates(const GdnShape& s, const GdnWeights& w, const float* a, const float* b, float* gate, float* beta, int N, cudaStream_t st) {
    const int total = N * s.hv;
    if (s.hv == 32) {
        if (N == 1) {
            gates_decode_w32_kernel<<<1, 32, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta);
            return;
        }
        if (total >= 128 && (total & 3) == 0 &&
            is_al16(a) && is_al16(b) && is_al16(w.dt_bias) && is_al16(w.ssm_a) && is_al16(gate) && is_al16(beta)) {
            const int total4 = total >> 2;
            const int blk = total4 < 128 ? total4 : 128;
            gates_hv32_vec4_kernel<<<(total4 + blk - 1) / blk, blk, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, total4);
            return;
        }
        const int blk = total < 128 ? total : 128;
        gates_hv32_kernel<<<(total + blk - 1) / blk, blk, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, total);
        return;
    }
    gates_kernel<<<(total + 127) >> 7, 128, 0, st>>>(a, b, w.dt_bias, w.ssm_a, gate, beta, s.hv, total);
}

// Hoisted env configuration (refreshed at init/reset/assign; zero per-layer std::getenv no static-const caching).
struct GdnEnvCfg {
    bool initialized = false;
    bool commit_state_only = true;
    bool hip_no_chunk = false;
    bool no_chunk = false;
    bool tc_scan = true;
    bool conv_fold = true;
    int conv_tile = 0;
    bool legacy_double_tail = false;
    bool state_bf16 = false;
};
GdnEnvCfg g_gdn_env;

void gdn_refresh_env() {
    g_gdn_env.commit_state_only = env_int("STRATA_Q4_GDN_COMMIT_STATE_ONLY", 1) != 0;
    g_gdn_env.hip_no_chunk = env_set("STRATA_Q4_HIP_NO_CHUNK");
    g_gdn_env.no_chunk = env_set("STRATA_Q4_NO_CHUNK");
    g_gdn_env.tc_scan = env_int("STRATA_Q4_PF_GDN_TC", 1) != 0;
    const int cf_v = env_int("STRATA_Q4_GDN_CONV_FOLD", -1);
    g_gdn_env.conv_fold = cf_v >= 0 ? (cf_v != 0) : (env_int("STRATA_GDN_FUSE_GFX11", 1) != 0);
    g_gdn_env.conv_tile = env_int("STRATA_Q4_CONV_TILE", -1);
    g_gdn_env.legacy_double_tail = env_int("STRATA_Q4_GDN_LEGACY_DOUBLE_TAIL", 0) != 0;
#if defined(STRATA_USE_HIP)
    g_gdn_env.state_bf16 = env_int("STRATA_Q4_GDN_STATE_BF16", 0) != 0;
#else
    g_gdn_env.state_bf16 = false;
#endif
    g_gdn_env.initialized = true;
}

inline const GdnEnvCfg& gdn_env() {
    if (!g_gdn_env.initialized) gdn_refresh_env();
    return g_gdn_env;
}

#if defined(STRATA_USE_HIP)
__device__ __forceinline__ float gdn_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}
__device__ __forceinline__ uint16_t gdn_f32_to_bf16_rne(float v) {
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    const uint32_t round_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t) ((u + round_bias) >> 16);
}

// Named Wave32 split-K T=1 GDN recurrence functor (gfx1101 / RDNA3):
//   kRg = 8 (1 wave32 per rg slice), kRpg = 128/8 = 16 rows/thread, GS_COLS = 32 cols/WG
//   256 threads/WG = 8 wave32 waves; ~3.125 KiB LDS (sk[128]+sq[128]+sv[32]+redk[256]+redo[256]);
//   halves per-thread state registers (32 -> 16 FP32 VGPRs) vs RG=4.
template <bool BF16_STATE>
struct GdnStepSplitT1W32Kernel {
    static constexpr int kRg = 8;
    static constexpr int kGsCols = 32;
    static constexpr int kRpg = S / kRg;   // 16 rows/thread

    __device__ __forceinline__ void operator()(
        float* __restrict__ state, const float* __restrict__ hbuf,
        const float* __restrict__ gate, const float* __restrict__ beta,
        float* __restrict__ y, int h_k, int h_v, bool grouped,
        float* __restrict__ sk, float* __restrict__ sq, float* __restrict__ sv,
        float* __restrict__ redk, float* __restrict__ redo) const {
        const int grp = (int) blockIdx.x;
        const int head = grp / (S / kGsCols);
        const int c0 = (grp % (S / kGsCols)) * kGsCols;
        const int tid = (int) threadIdx.x;
        const int lc = tid & (kGsCols - 1);   // lane within wave32 (0..31)
        const int rg = tid >> 5;              // wave32 id (0..7)
        const int col = c0 + lc;
        const int qh = grouped ? (head / (h_v / h_k)) : (head % h_k);
        const int qk = S * h_k;
        if (tid < S) {
            sk[tid] = hbuf[(size_t) (qk + qh * S + tid)];
            sq[tid] = hbuf[(size_t) (qh * S + tid)];
        } else if (tid < S + kGsCols) {
            const int l = tid - S;
            sv[l] = hbuf[(size_t) (2 * qk + head * S + c0 + l)];
        }
        float s[kRpg];
        const size_t row_stride = (size_t) h_v * (size_t) S;
        const size_t st_off = ((size_t) (rg * kRpg) * (size_t) h_v + (size_t) head) * (size_t) S + (size_t) col;
        if constexpr (BF16_STATE) {
            const uint16_t* base16 = reinterpret_cast<const uint16_t*>(state) + st_off;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) s[r] = gdn_bf16_to_f32(base16[(size_t) r * row_stride]);
        } else {
            const float* base = state + st_off;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) s[r] = base[(size_t) r * row_stride];
        }
        __syncthreads();
        const float g = q4_safe_decay_exp(gate[head]);
        const float bt_raw = beta[head];
        const float bt = isfinite(bt_raw) ? fminf(fmaxf(bt_raw, 0.0f), 1.0f) : 0.0f;
        const float* kt = sk + rg * kRpg;
        const float* qt = sq + rg * kRpg;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg; ++r) kv = fmaf(s[r], kt[r], kv);
        redk[rg * kGsCols + lc] = kv;
        __syncthreads();
        const float kv_col =
            ((redk[lc] + redk[kGsCols + lc]) + (redk[2 * kGsCols + lc] + redk[3 * kGsCols + lc])) +
            ((redk[4 * kGsCols + lc] + redk[5 * kGsCols + lc]) + (redk[6 * kGsCols + lc] + redk[7 * kGsCols + lc]));
        const float raw_delta = (sv[lc] - g * kv_col) * bt;
        const float delta = isfinite(raw_delta) ? raw_delta : 0.0f;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRpg; ++r) {
            s[r] = fmaf(g, s[r], kt[r] * delta);
            o = fmaf(s[r], qt[r], o);
        }
        redo[rg * kGsCols + lc] = o;
        __syncthreads();
        if (rg == 0) {
            const float o_col =
                ((redo[lc] + redo[kGsCols + lc]) + (redo[2 * kGsCols + lc] + redo[3 * kGsCols + lc])) +
                ((redo[4 * kGsCols + lc] + redo[5 * kGsCols + lc]) + (redo[6 * kGsCols + lc] + redo[7 * kGsCols + lc]));
            y[(size_t) (head * S + col)] = o_col * rsqrtf((float) S);
        }
        if constexpr (BF16_STATE) {
            uint16_t* wb16 = reinterpret_cast<uint16_t*>(state) + st_off;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) wb16[(size_t) r * row_stride] = gdn_f32_to_bf16_rne(s[r]);
        } else {
            float* wb = state + st_off;
#pragma unroll
            for (int r = 0; r < kRpg; ++r) wb[(size_t) r * row_stride] = s[r];
        }
    }
};

template <bool BF16_STATE>
__global__ void __launch_bounds__(256, 2) gdn_step_split_t1_w32_kernel(
    float* __restrict__ state, const float* __restrict__ hbuf,
    const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v, bool grouped) {
    __shared__ alignas(16) float sk[S], sq[S], sv[32], redk[8 * 32], redo[8 * 32];
    GdnStepSplitT1W32Kernel<BF16_STATE>{}(state, hbuf, gate, beta, y, h_k, h_v, grouped, sk, sq, sv, redk, redo);
}
#endif  // STRATA_USE_HIP

__global__ void __launch_bounds__(1) set_keep_kernel(int32_t* keep, int n) { keep[0] = n; }
void set_keep(GdnScratch& sc, int n, cudaStream_t st) { set_keep_kernel<<<1, 1, 0, st>>>(sc.keep, n); }   // no host copy: nothing synchronises the stream

}  // namespace

bool gdn_state_bf16_enabled() { return gdn_env().state_bf16; }
size_t gdn_state_bytes(const GdnShape& s) {
    return (size_t) s.hv * s.S * s.S * (gdn_env().state_bf16 ? sizeof(uint16_t) : sizeof(float));
}
size_t gdn_hist_bytes(const GdnShape& s) { return (size_t) s.conv_dim() * (s.conv_k - 1) * sizeof(float); }

size_t gdn_scratch_bytes(const GdnShape& s, int max_n) {
    return al16((size_t) max_n * s.conv_dim() * 4) + 2 * al16((size_t) max_n * s.hv * 4) + al16((size_t) max_n * s.val_dim() * 4) + 16;
}
bool gdn_scratch_assign(const GdnShape& s, int max_n, void* base, GdnScratch& o) {
    if (!base || max_n <= 0) return false;
    gdn_refresh_env();
    uint8_t* p = (uint8_t*) base;
    o.max_n = max_n;
    o.h = (float*) p;    p += al16((size_t) max_n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.beta = (float*) p; p += al16((size_t) max_n * s.hv * 4);
    o.oc = (float*) p;   p += al16((size_t) max_n * s.val_dim() * 4);
    o.keep = (int32_t*) p;
    return true;
}
size_t gdn_verify_bytes(const GdnShape& s) {
    const size_t n = kGdnVerifyMax;
    return 2 * al16(n * s.conv_dim() * 4) + 2 * al16(n * s.hv * 4) + al16(n * s.val_dim() * 4);
}
bool gdn_verify_assign(const GdnShape& s, void* base, GdnVerifyBuf& o) {
    if (!base) return false;
    gdn_refresh_env();
    const size_t n = kGdnVerifyMax;
    uint8_t* p = (uint8_t*) base;
    o.qkv = (float*) p;  p += al16(n * s.conv_dim() * 4);
    o.h = (float*) p;    p += al16(n * s.conv_dim() * 4);
    o.gate = (float*) p; p += al16(n * s.hv * 4);
    o.beta = (float*) p; p += al16(n * s.hv * 4);
    o.z = (float*) p;
    o.n = 0;
    return true;
}

void gdn_ssm_a_from_alog(const float* A_log, float* ssm_a, int hv, cudaStream_t st) { ssm_a_kernel<<<(hv + 127) >> 7, 128, 0, st>>>(A_log, ssm_a, hv); }

void gdn_state_reset(const GdnShape& s, const GdnState& st, cudaStream_t stream) {
    gdn_refresh_env();
    const size_t s_bytes = gdn_state_bytes(s);
    const size_t h_bytes = gdn_hist_bytes(s);
    if (st.S && st.hist && reinterpret_cast<const uint8_t*>(st.hist) == reinterpret_cast<const uint8_t*>(st.S) + s_bytes) {
        cudaMemsetAsync(st.S, 0, s_bytes + h_bytes, stream);
        return;
    }
    cudaMemsetAsync(st.S, 0, s_bytes, stream);
    cudaMemsetAsync(st.hist, 0, h_bytes, stream);
}

bool gdn_run(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const float* qkv, const float* z, const float* a, const float* b,
             int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > sc.max_n) return fail(err, "gdn_run: N out of range of the scratch");
    if (N > 1 && gdn_env().state_bf16) {
        return fail(err, "gdn_run: STRATA_Q4_GDN_STATE_BF16=1 is decode-only (N==1); N>1 would overflow BF16 state buffer as FP32");
    }
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
#if defined(__HIP_PLATFORM_AMD__)
    swift_gdn_runtime_hook_once(N, C, s.conv_k);
#endif
    namespace K = strata::kernels;
    gates(s, w, a, b, sc.gate, sc.beta, N, stream);
    if (N == 1) {   // decode: the fused Flash-Next kernels
#if defined(STRATA_USE_HIP)
        if (gdn_env().state_bf16) {
            K::fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
            const int blocks = s.hv * (S / 32);
            gdn_step_split_t1_w32_kernel<true><<<blocks, 256, 0, stream>>>(
                st.S, sc.h, sc.gate, sc.beta, sc.oc, s.hk, s.hv, /*grouped=*/true);
            out_norm_kernel<<<s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
            return launch_ok(err, "gdn_run(decode_bf16_w32)");
        }
#endif
        K::fused_gdn_conv_l2(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps, stream);
        K::fused_gdn_step_norm(st.S, sc.h, sc.h + (size_t) s.hk * S, sc.h + (size_t) 2 * s.hk * S, sc.gate, sc.beta, z, w.norm, kEps, y, s.hk, s.hv, stream);
        return launch_ok(err, "gdn_run(decode)");
    }
    const GdnEnvCfg& cfg = gdn_env();
    namespace w5 = strata::gfx1101::ext_wave5;
    const w5::LinearAttnChunkConfig w5_chunk{
        /*bt=*/(N >= 64 ? 64 : 32), /*bc=*/16, /*bk=*/32, /*bv=*/32,
        /*stages=*/1, /*num_waves=*/2, /*elem_bytes=*/2};
    const bool w5_chunk_ok = w5_chunk.fits_gfx1101();
#if defined(STRATA_USE_HIP)
    // HIP (gfx11 / gfx12): hoisted env config (zero per-layer std::getenv); STRATA_Q4_HIP_NO_CHUNK=1 forces window kernels.
    const bool no_chunk = cfg.hip_no_chunk || !w5_chunk_ok;
    const bool tc_scan = cfg.tc_scan && w5_chunk_ok;
    // Wave 18 (Muse #5 GDN conv-fold, default ON on HIP; STRATA_Q4_GDN_CONV_FOLD=0 disables):
    // folds conv+SiLU+L2 into compact FP16 hbuf (2x lower h VRAM bandwidth) + H16 WMMA prep/scan for full chunk_bt chunks.
    if (tc_scan && !no_chunk && N >= w5_chunk.bt && w5_chunk.bt == 64) {
        if (cfg.conv_fold && gdn_wmma_conv_scan(st.hist, qkv, w.conv, sc.h, st.S, sc.gate, sc.beta, z, w.norm, kEps, kEps, sc.oc, N, y, stream)) {
            conv_hist_kernel<<<(C + 127) >> 7, 128, 0, stream>>>(st.hist, qkv, N, C);
            return launch_ok(err, "gdn_run(wmma conv-fold)");
        }
    }
#endif
    const int c_blocks = C >> 7;
    int conv_tile = cfg.conv_tile;
#if defined(STRATA_USE_HIP)
    if (conv_tile < 0) {
        conv_tile = 0;
        if (N >= 8 && c_blocks > 0) {
            constexpr int kCands[4] = {64, 32, 16, 8};
            for (int cand : kCands) {
                if (cand <= w5_chunk.bt && N >= cand) {
                    const uint32_t nt = w5::ceil_div_u32(static_cast<uint32_t>(N), static_cast<uint32_t>(cand));
                    if (static_cast<uint32_t>(c_blocks) * nt >= w5::kNumCUs || cand == 8) {
                        conv_tile = cand;
                        break;
                    }
                }
            }
        }
    }
#else
    if (conv_tile < 0) conv_tile = 0;
#endif
    if (conv_tile == 64) {
        conv_l2_temporal_tiled_kernel<64><<<dim3((N + 63) >> 6, c_blocks), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, N, C, qk_heads, kEps);
    } else if (conv_tile == 32) {
        conv_l2_temporal_tiled_kernel<32><<<dim3((N + 31) >> 5, c_blocks), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, N, C, qk_heads, kEps);
    } else if (conv_tile == 16) {
        conv_l2_temporal_tiled_kernel<16><<<dim3((N + 15) >> 4, c_blocks), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, N, C, qk_heads, kEps);
    } else if (conv_tile == 8) {
        conv_l2_temporal_tiled_kernel<8><<<dim3((N + 7) >> 3, c_blocks), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, N, C, qk_heads, kEps);
    } else {
        conv_l2_kernel<<<dim3(N, c_blocks), S, 0, stream>>>(st.hist, qkv, w.conv, sc.h, C, qk_heads, kEps);
    }
    conv_hist_kernel<<<(C + 127) >> 7, 128, 0, stream>>>(st.hist, qkv, N, C);
    if (!launch_ok(err, "gdn_run(conv)")) return false;
    // the 64-token chunks (FP32 chunk-parallel scan, prefill/gdn_chunk.cu) then the remainder through the window kernels in groups of <= 16
#if defined(STRATA_USE_HIP)
    const int T64 = (no_chunk || w5_chunk.bt < 64) ? 0 : (N & ~(w5_chunk.bt - 1));
#else
    // Pascal (sm_60 / sm_61) cannot give prefill/gdn_chunk.cu its dynamic shared memory (> 48 KB per block: "gdn_chunk kkt: invalid argument"): below compute capability 7 every token goes through the
    // window kernels, as on HIP.  STRATA_Q4_NO_CHUNK=1 forces that path on any card (A/B)
    static const bool cc_lt_7 = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) return major < 7;
        return false;
    }();
    const bool no_chunk = cc_lt_7 || cfg.no_chunk;
    const int T64 = no_chunk ? 0 : (N & ~63);
#endif
    if (T64 > 0) {
        // STRATA_Q4_PF_GDN_TC (0.2.27): the scan on the tensor cores (q4_gdn_tc.cu, sm_80+, f16x3 products); 0 = the FP32 chunk scan below
#if defined(STRATA_USE_HIP)
        // HIP (gfx11 / gfx12): the WMMA chunk scan with the norm fused (q4_gdn_wmma.cu), default ON (gdn_wmma_scan itself declines on other targets); STRATA_Q4_PF_GDN_TC=0 is the kill switch
        if (tc_scan && gdn_wmma_scan(st.S, sc.h, sc.gate, sc.beta, z, w.norm, kEps, sc.oc, T64, y, stream)) {
            if (!launch_ok(err, "gdn_run(wmma chunk)")) return false;
        } else {
            strata::prefill::gdn_chunk_recurrence(st.S, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
            out_norm_kernel<<<T64 * s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
            if (!launch_ok(err, "gdn_run(chunk)")) return false;
        }
#else
        const bool tc_scan = cfg.tc_scan;   // default ON (gdn_tc_scan itself declines below sm_80); STRATA_Q4_PF_GDN_TC=0 is the kill switch
        if (!(tc_scan && gdn_tc_scan(st.S, sc.h, sc.gate, sc.beta, sc.oc, T64, stream)))
            strata::prefill::gdn_chunk_recurrence(st.S, sc.h, sc.gate, sc.beta, sc.oc, T64, stream);
        out_norm_kernel<<<T64 * s.hv, S, 0, stream>>>(sc.oc, z, w.norm, y, kEps);
        if (!launch_ok(err, "gdn_run(chunk)")) return false;
#endif
    }
    // Single-pass tail recurrence: gdn_step_norm_multi(..., sc.keep, stream, /*t_out_begin=*/0)
    // computes identical y outputs AND commits st.S in 1 pass (eliminates 2x duplicate 60 MB GDN state read).
    // Kill-switch: STRATA_Q4_GDN_LEGACY_DOUBLE_TAIL=1 restores the legacy 2-pass call for A/B debugging.
    const bool legacy_double_tail = (T64 < N) && cfg.legacy_double_tail;
    for (int t0 = T64; t0 < N; t0 += kGdnVerifyMax) {
        const int n = std::min(kGdnVerifyMax, N - t0);
        set_keep(sc, n, stream);
        if (legacy_double_tail) {
            K::gdn_step_norm_multi(st.S, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                                   kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, nullptr, stream);   // legacy outputs-only pass
        }
        K::gdn_step_norm_multi(st.S, sc.h + (size_t) t0 * C, C, sc.gate + (size_t) t0 * s.hv, sc.beta + (size_t) t0 * s.hv, z + (size_t) t0 * s.val_dim(), w.norm,
                               kEps, y + (size_t) t0 * s.val_dim(), s.hk, s.hv, n, sc.keep, stream);       // outputs + state commit in 1 pass
    }
    return launch_ok(err, "gdn_run(tail)");
}

bool gdn_verify(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, const float* qkv, const float* z, const float* a,
                const float* b, int N, float* y, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (N < 1 || N > kGdnVerifyMax) return fail(err, "gdn_verify: N out of range");
    if (gdn_env().state_bf16) {
        return fail(err, "gdn_verify: STRATA_Q4_GDN_STATE_BF16=1 is unsupported on FP32 verify kernel");
    }
    const int C = s.conv_dim(), qk_heads = 2 * s.hk;
    namespace K = strata::kernels;
    gates(s, w, a, b, vb.gate, vb.beta, N, stream);
    // Wave 10: skip 30x per-step D2D copy when caller already wrote QKV directly into vb.qkv (qkv == vb.qkv).
    if (qkv != vb.qkv) {
        const cudaError_t e = cudaMemcpyAsync(vb.qkv, qkv, (size_t) N * C * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) { err = std::string("gdn_verify(qkv copy): ") + cudaGetErrorString(e); return false; }
    }
    // State-only commit (t_out_begin=n) never reads vb.z; skip 30x per-step D2D copy unless legacy output commit is forced.
    if (!gdn_env().commit_state_only && z != vb.z) {
        const cudaError_t e = cudaMemcpyAsync(vb.z, z, (size_t) N * s.val_dim() * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        if (e != cudaSuccess) { err = std::string("gdn_verify(z copy): ") + cudaGetErrorString(e); return false; }
    }
    K::gdn_conv_l2_multi(st.hist, qkv, w.conv, vb.h, C, qk_heads, kEps, N, stream);     // history NOT written
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, z, w.norm, kEps, y, s.hk, s.hv, N, nullptr, stream);   // state NOT written
    vb.n = N;
    (void) sc;
    return launch_ok(err, "gdn_verify");
}

// graph form of the commit: the window size n is a constant of the graph, the accepted count is read from DEVICE memory (0 .. n leaves nothing to do for 0)
bool gdn_commit_dev(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, const GdnVerifyBuf& vb, int n, const int32_t* keep_dev, cudaStream_t stream,
                    std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (n < 1 || n > kGdnVerifyMax) return fail(err, "gdn_commit_dev: n out of range");
    if (gdn_env().state_bf16) {
        return fail(err, "gdn_commit_dev: STRATA_Q4_GDN_STATE_BF16=1 is unsupported on FP32 commit kernel");
    }
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    K::gdn_conv_commit(st.hist, vb.qkv, C, keep_dev, stream);
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, n, keep_dev, stream,
                           gdn_env().commit_state_only ? n : 0);
    return launch_ok(err, "gdn_commit_dev");
}

bool gdn_commit(const GdnShape& s, const GdnWeights& w, const GdnState& st, GdnScratch& sc, GdnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err, bool write_keep) {
    if (!shape_ok(s, err)) return false;
    if (n_keep < 0 || n_keep > vb.n) return fail(err, "gdn_commit: n_keep out of range");
    if (gdn_env().state_bf16) {
        return fail(err, "gdn_commit: STRATA_Q4_GDN_STATE_BF16=1 is unsupported on FP32 commit kernel");
    }
    if (n_keep == 0) { vb.n = 0; return true; }
    namespace K = strata::kernels;
    const int C = s.conv_dim();
    if (write_keep) set_keep(sc, n_keep, stream);
    K::gdn_conv_commit(st.hist, vb.qkv, C, sc.keep, stream);
    K::gdn_step_norm_multi(st.S, vb.h, C, vb.gate, vb.beta, vb.z, w.norm, kEps, sc.oc, s.hk, s.hv, vb.n, sc.keep, stream,
                           gdn_env().commit_state_only ? vb.n : 0);
    vb.n = 0;
    return launch_ok(err, "gdn_commit");
}

}  // namespace strata::q4lite
