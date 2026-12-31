// src/kernels/cuda/verify_kernels_gdn.cuh - GDN verify/commit kernels (included by verify_kernels.cu inside strata::kernels).
#pragma once

namespace {

inline bool gdn_split_env() {
    return env_eq1("STRATA_GDN_SPLIT");
}
inline bool gdn_commit_split_env() {
    const bool s_on = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0' || e[1] != '\0';
    }();
    return s_on;
}
inline bool gdn_dbg_env() {
    return env_eq1("STRATA_DBG_GDN");
}

constexpr int S = 128;          // GDN state size
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "verify_kernels is compiled for core/geometry.hpp");
constexpr int RG = 4;
constexpr int RPG = S / RG;
constexpr int kGdnLdsStride = S + 1;  // +1 float padding (129 dwords, gcd(129, 32) == 1) for bank-conflict-free LDS
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "verify_kernels_gdn gfx1101 path requires Wave32");
#endif

// WGP-safe LDS-only barrier for RDNA3 (gfx1101, ROCm 10.2): waits on lgkmcnt(0) without draining in-flight vmcnt.
// Preserves __syncthreads() identically on CUDA (sm_86 / NVIDIA) and non-RDNA3 targets.
__device__ __forceinline__ void gdn_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_GDN_COMMIT_LB __launch_bounds__(256, 4)
#define STRATA_GDN_STEP_LB __launch_bounds__(S * RG, 1)
#define STRATA_GDN_OUT_LB __launch_bounds__(S * RG, 2)
#else
#define STRATA_GDN_COMMIT_LB __launch_bounds__(256)
#define STRATA_GDN_STEP_LB __launch_bounds__(S * RG)
#define STRATA_GDN_OUT_LB __launch_bounds__(S * RG)
#endif

// `commit` (one token): the history then keeps it - [hist1, hist2, x_0], each thread its channel's, after reading them
__device__ __forceinline__ void gdn_conv_l2_body(const int bx, const int by, float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    __shared__ __align__(16) float part[S / 32];
    const int t = t_begin + by;
    const int c = bx * S + threadIdx.x;
    const size_t hbase = (size_t) c * 3;
    // the window of token t: [hist0, hist1, hist2, x_0, ..., x_t], its last four entries
    float win[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = t + j;          // index into [hist(3) | x...]
        win[j] = src < 3 ? hist[hbase + src] : qkv[(size_t) (src - 3) * C + c];
    }
    const float v0 = win[0], v1 = win[1], v2 = win[2], x = qkv[(size_t) t * C + c];
    if (commit) {
        hist[hbase] = v1;
        hist[hbase + 1] = v2;
        hist[hbase + 2] = x;
    }
    const float4 w4 = __ldg(reinterpret_cast<const float4*>(w + c * 4));
    float sum = v0 * w4.x + v1 * w4.y + v2 * w4.z + x * w4.w;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) bx < qk_heads) {
        float sq = y * y;
        sq = vk_warp_sum_f32(sq);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        gdn_lds_barrier();
        const float ss = part[0] + part[1] + part[2] + part[3];
        y *= rsqrtf(ss + eps);
    }
    h[(size_t) t * C + c] = y;
}

__global__ void __launch_bounds__(S, 4) gdn_conv_l2_multi_kernel(float* hist, const float* __restrict__ qkv,
                                                              const float* __restrict__ w, float* __restrict__ h,
                                                              int C, int qk_heads, float eps, int t_begin, bool commit) {
    gdn_conv_l2_body(blockIdx.x, blockIdx.y, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
}

__device__ __forceinline__ void gdn_conv_commit_channel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        int C, int c, int n) {
    const size_t hbase = (size_t) c * 3;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[hbase + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[hbase] = seq[0];
    hist[hbase + 1] = seq[1];
    hist[hbase + 2] = seq[2];
}

__global__ void STRATA_GDN_COMMIT_LB gdn_conv_commit_kernel(float* __restrict__ hist, const float* __restrict__ qkv, int C,
                                       const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    gdn_conv_commit_channel(hist, qkv, C, c, n);
}

template <int MAX_T, bool EXACT_T>
__device__ __forceinline__ void gdn_ab_accum_pass(const uint4* w4, const float* __restrict__ x,
                                                  float (&acc)[MAX_T], int j, int n, int T) {
    const uint4 wv = vk_nt_load(w4 + j);
    const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
    const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
    const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
    const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
    const float* xj = x + j * 8;
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        const float* xt = xj + (size_t) t * n;
        const float4 xa = __ldg(reinterpret_cast<const float4*>(xt));
        const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + 4));
        float a = acc[t];
        a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
        a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
        a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
        a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
        acc[t] = a;
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false, int ROWS_PER_BLOCK = 2>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * ROWS_PER_BLOCK + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
    if (fast != 0 && n == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 1): 10 constant passes, bitwise identical to general loop.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#pragma unroll 2
#else
#pragma unroll
#endif
        for (int jj = 0; jj < 10; ++jj) gdn_ab_accum_pass<MAX_T, EXACT_T>(w4, x, acc, lane + 32 * jj, n, T);
    } else if (fast != 0 && n == 2048) {
        // q4_lite (n = 2048: 8 constant passes, bitwise identical to general loop; unroll 2 caps VGPRs <= 96 on gfx1101)
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#pragma unroll 2
#else
#pragma unroll
#endif
        for (int jj = 0; jj < 8; ++jj) gdn_ab_accum_pass<MAX_T, EXACT_T>(w4, x, acc, lane + 32 * jj, n, T);
    } else {
        for (int j = lane; j < n / 8; j += 32) gdn_ab_accum_pass<MAX_T, EXACT_T>(w4, x, acc, j, n, T);
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
        a = vk_warp_sum_f32(a);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
constexpr int kGdnAbRowsPerBlock = 1;
#else
constexpr int kGdnAbRowsPerBlock = 2;
#endif

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__global__ void __launch_bounds__(32 * kGdnAbRowsPerBlock, (kGdnAbRowsPerBlock == 1 ? 8 : 4))
gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                    const uint16_t* __restrict__ wb,
                    const float* __restrict__ dt,
                    const float* __restrict__ ssm_a, float* __restrict__ gate,
                    float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T, kGdnAbRowsPerBlock>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

// 143-amdk (STRATA_FUSE_CONVAB): the conv + L2 norm and the a/b projections in ONE launch.  Compact 1D grid:
// blocks [0, ab_blocks) run 4 full Wave32s/block (0 idle waves, 0 empty token-row blocks) for a/b, and
// blocks [ab_blocks, ab_blocks + conv_blocks * T) run the conv + L2 body with identical arithmetic order.
template <int MAX_T, bool EXACT_T>
__global__ void __launch_bounds__(S, 2) gdn_conv_ab_kernel(int conv_blocks, float* hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h, int C, int qk_heads,
                                                        float eps, int t_begin, bool commit, const float* __restrict__ x,
                                                        const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
                                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                                        float* __restrict__ gate, float* __restrict__ beta, int n, int h_v, int T,
                                                        int fast) {
    const int ab_blocks = (2 * h_v + 3) >> 2;  // 4 Wave32s/block (128 threads = S); a/b first for longer dot chain
    const int bid = (int) blockIdx.x;
    if (bid < ab_blocks) {
        gdn_ab_body<MAX_T, EXACT_T, 4>(bid, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
    } else {
        const int cb = bid - ab_blocks;
        const int by = (EXACT_T && MAX_T == 1) ? 0 : (cb / conv_blocks);
        const int bx = (EXACT_T && MAX_T == 1) ? cb : (cb - by * conv_blocks);
        gdn_conv_l2_body(bx, by, hist, qkv, w, h, C, qk_heads, eps, t_begin, commit);
    }
}

// State-only commit kernel: each head's 128 independent state columns are split across 4 blocks of 32 columns
// (48 * 4 = 192 blocks of 128 threads across all SMs, vs 48 blocks of 512 threads), with no sq/o/norm/z/y work.
// DBG (STRATA_DBG_GDN=1, #937): a window count the launch never allowed (n_keep is read from device memory; n_max is the
// rows the window holds) is reported and the commit skipped, where the fault would be a memory-aperture violation
__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n);

template <bool DBG>
__global__ void __launch_bounds__(32 * RG, 2) gdn_step_commit_kernel(float* __restrict__ state,
                                                                  const float* __restrict__ hbuf, int C,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  int h_k, int h_v,
                                                                  const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0) return;
    if (DBG && n > n_max) {
        if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0)
            printf("strata DBG: gdn_step_commit: n_keep %d is past the window's %d rows: commit skipped (#937)\n", n, n_max);
        return;
    }
    gdn_step_commit_body(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// engine-latency: gdn_step_commit_kernel for every GDN layer of the commit in one launch (blockIdx.z = the layer); each
// layer's blocks run gdn_step_commit_body on that layer's state and rows, exactly as its own launch did
__global__ void __launch_bounds__(32 * RG, 2) gdn_step_commit_layers_kernel(float* __restrict__ state, long long state_stride,
                                                                         const float* __restrict__ hbuf, long long h_stride,
                                                                         int C, const float* __restrict__ gate,
                                                                         const float* __restrict__ beta, long long gb_stride,
                                                                         int h_k, int h_v, const int32_t* __restrict__ n_keep) {
    const int n = *n_keep;
    if (n <= 0) return;
    const long long z = blockIdx.z;
    gdn_step_commit_body(state + z * state_stride, hbuf + z * h_stride, C, gate + z * gb_stride, beta + z * gb_stride, h_k,
                         h_v, n);
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// State only: a (32 columns, 4 row groups) CTA is exactly four Wave32s.
// Each lane already loads one K element of its own group's 32-row dot.
// Broadcast within that wave, keeping only the cross-group sums in LDS.
// Keep one input row ahead regardless of the replay window length.
__device__ __forceinline__ float gdn_key_lane(float key, int r) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(key), r));
#else
    return __shfl_sync(0xffffffffu, key, r, 32);
#endif
}

__device__ __forceinline__ void gdn_rolling_state(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                   const float* __restrict__ gate, const float* __restrict__ beta,
                                                   int h_k, int h_v, int n) {
    static_assert(RG == 4 && RPG == 32);
    if (n <= 0) return;
    __shared__ __align__(16) float red[2][RG][32];
    const int head = blockIdx.x, lane = threadIdx.x, rg = threadIdx.y;
    const auto layout = gdn_rolling::locate(head, blockIdx.y, rg, lane, h_k, h_v);
    const int col = layout.col;
    const float* hbuf_k = hbuf + layout.k;
    const float* hbuf_v = hbuf + layout.v;
    const float* gate_h = gate + head;
    const float* beta_h = beta + head;
    float kn = __ldg(hbuf_k), vn = __ldg(hbuf_v), gn = __ldg(gate_h), bn = __ldg(beta_h);
    const size_t stride = layout.stride;
    float* const base = state + layout.base;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * stride + col];
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const float key = kn, value = vn, g = __expf(gn), b = bn;
        if (t + 1 < n) {
            hbuf_k += C;
            hbuf_v += C;
            gate_h += h_v;
            beta_h += h_v;
            kn = __ldg(hbuf_k);
            vn = __ldg(hbuf_v);
            gn = __ldg(gate_h);
            bn = __ldg(beta_h);
        }
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            kv = fmaf(s[r], gdn_key_lane(key, r), kv);
        const int buf = t & 1;
        red[buf][rg][lane] = kv;
        gdn_lds_barrier();  // All four partials in red[buf] are visible.
        const float kv_col = red[buf][0][lane] + red[buf][1][lane] + red[buf][2][lane] + red[buf][3][lane];
        const float delta = (value - g * kv_col) * b;
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            s[r] = fmaf(g, s[r], gdn_key_lane(key, r) * delta);
    }
    // The 32 row pointers otherwise survive every replay iteration, taking
    // 64 VGPRs. Force address rematerialization on writeback. The empty
    // tied asm preserves the column; address arithmetic can be repeated.
    int write_col = col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(write_col));
#endif
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * stride + write_col] = s[r];
}

template<bool Layers>
__global__ void __launch_bounds__(32 * RG, 4)
gdn_rolling_commit_kernel(float* __restrict__ state, long long state_stride,
                          const float* __restrict__ hbuf, long long h_stride, int C,
                          const float* __restrict__ gate, const float* __restrict__ beta,
                          long long gb_stride, int h_k, int h_v, const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0 || n > n_max) return;
    if constexpr (Layers) {
        const long long z = blockIdx.z;
        state += z * state_stride;
        hbuf += z * h_stride;
        gate += z * gb_stride;
        beta += z * gb_stride;
    }
    gdn_rolling_state(state, hbuf, C, gate, beta, h_k, h_v, n);
}

// Same all-layer grid as rolling commit. The history is independent of
// every state row and input (verified before capture); one thread owns
// all three words of one channel. No early exit for excess threads: all
// four waves must participate in the state-reduction barriers below.
__global__ void __launch_bounds__(32 * RG, 4)
gdn_fused_commit_kernel(float* __restrict__ state, long long state_stride, long long conv_off,
                        const float* __restrict__ qkv, long long qkv_stride,
                        const float* __restrict__ hbuf, long long h_stride, int C,
                        const float* __restrict__ gate, const float* __restrict__ beta,
                        long long gb_stride, int h_k, int h_v, const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0 || n > n_max) return;
    const long long z = blockIdx.z;
    float* layer = state + z * state_stride;
    const auto ch = gdn_rolling::channel(blockIdx.x, blockIdx.y, threadIdx.y, threadIdx.x);
    gdn_rolling::append_history(layer + conv_off, qkv + z * qkv_stride, C, ch, n);
    gdn_rolling_state(layer, hbuf + z * h_stride, C, gate + z * gb_stride, beta + z * gb_stride, h_k, h_v, n);
}

// The verifier already paid for K^T S, exp(gate) and (V-g K^T S)*beta.
// This kernel has no reduction or LDS. It reuses the fused control's
// state/conv ownership and updates only the kept prefix, in time order.
__global__ void __launch_bounds__(32 * RG, 2)
gdn_recorded_commit_kernel(float* __restrict__ state, long long state_stride, long long conv_off,
                           const float* __restrict__ qkv, long long qkv_stride,
                           const float* __restrict__ hbuf, long long h_stride, int C,
                           const float* __restrict__ commit_log, int h_k, int h_v,
                           const int32_t* __restrict__ n_keep, int n_max) {
    const int n = *n_keep;
    if (n <= 0 || n > n_max) return;
    const long long z = blockIdx.z;
    float* layer = state + z * state_stride;
    const auto ch = gdn_rolling::channel(blockIdx.x, blockIdx.y, threadIdx.y, threadIdx.x);
    gdn_rolling::append_history(layer + conv_off, qkv + z * qkv_stride, C, ch, n);
    const int head = blockIdx.x, lane = threadIdx.x, rg = threadIdx.y;
    const auto layout = gdn_rolling::locate(head, blockIdx.y, rg, lane, h_k, h_v);
    const float* keys = hbuf + z * h_stride + layout.k;
    const float* log = commit_log + (size_t) z * n_max * gdn_commit_log::stride(h_v);
    float* const base = layer + layout.base;
    float s[RPG];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * layout.stride + layout.col];
#pragma unroll 1
    for (int t = 0; t < n; ++t) {
        const float key = __ldg(keys + (size_t) t * C);
        const float g = __ldg(log + gdn_commit_log::decay_word(t, h_v, head));
        const float d = __ldg(log + gdn_commit_log::delta_word(t, h_v, head, layout.col));
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            s[r] = gdn_commit_log::apply(s[r], g, gdn_key_lane(key, r), d);
    }
    int write_col = layout.col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(write_col));
#endif
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * layout.stride + write_col] = s[r];
}

template<bool Fuse = false>
inline bool gdn_rolling_env() {
    return env_eq1(Fuse ? "STRATA_GDN_FUSE_HISTORY" : "STRATA_GDN_ROLLING_COMMIT");
}
#endif

// engine-latency: gdn_conv_commit_kernel for every GDN layer in one launch (blockIdx.y = the layer)
__global__ void STRATA_GDN_COMMIT_LB gdn_conv_commit_layers_kernel(float* __restrict__ hist0, long long hist_stride, const float* __restrict__ qkv0,
                                              long long qkv_stride, int C, const int32_t* __restrict__ n_keep) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int n = *n_keep;
    if (n <= 0) return;
    gdn_conv_commit_channel(hist0 + (long long) blockIdx.y * hist_stride,
                            qkv0 + (long long) blockIdx.y * qkv_stride, C, c, n);
}

__device__ __forceinline__ void gdn_step_commit_body(float* __restrict__ state, const float* __restrict__ hbuf, int C,
                                                     const float* __restrict__ gate, const float* __restrict__ beta,
                                                     int h_k, int h_v, int n) {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    gdn_rolling_state(state, hbuf, C, gate, beta, h_k, h_v, n);
    return;
#endif
    __shared__ __align__(16) float sk[S];
    __shared__ __align__(16) float red[RG][32];
    const int head = blockIdx.x;
    const int col_local = threadIdx.x;
    const int col = blockIdx.y * 32 + col_local;
    const int rg = threadIdx.y;
    const int tid = rg * 32 + col_local;    // 0 .. 127
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        if (t > 0) gdn_lds_barrier();
        sk[tid] = ht[qk + qh * S + tid];
        gdn_lds_barrier();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col_local] = kv;
        gdn_lds_barrier();
        const float kv_col = red[0][col_local] + red[1][col_local] + red[2][col_local] + red[3][col_local];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
}

// S26 (STRATA_QFUSE=1): the q8_1 image of a 32-column block, written by the warp that holds those columns with
// native_quantize_q8_1_kernel's quantizer (the same XOR-tree max and sum, d = amax / 127, roundf(x / d), ds = (d, sum)).
struct GdnQ81 { half2 ds; int8_t qs[32]; };
__device__ __forceinline__ void gdn_q8_1_store(GdnQ81* __restrict__ xq, size_t idx, float xi) {
    // no contraction: xi is a product here, and fma(a, b, shfl) would round the first sum unlike the separate
    // quantizer, which reads xi from memory (S26 harness: ds.sum differed by 1 ulp without this)
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
    amax = fmaxf(amax, vk_shfl_xor_f32<16>(amax));
    amax = fmaxf(amax, vk_shfl_xor_f32<8>(amax));
    amax = fmaxf(amax, vk_shfl_xor_f32<4>(amax));
    amax = fmaxf(amax, vk_shfl_xor_f32<2>(amax));
    amax = fmaxf(amax, vk_shfl_xor_f32<1>(amax));
    sum += vk_shfl_xor_f32<16>(sum);
    sum += vk_shfl_xor_f32<8>(sum);
    sum += vk_shfl_xor_f32<4>(sum);
    sum += vk_shfl_xor_f32<2>(sum);
    sum += vk_shfl_xor_f32<1>(sum);
    const float d = q8_1_finite(q81_div(amax, 127.0f));   // #606: as native_quantize_q8_1_kernel - finite blocks bit for bit (#3948: and its division)
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx >> 5].qs[idx & 31] = q;
    if ((idx & 31) == 0) xq[idx >> 5].ds = q8_1_ds(d, sum);   // #606: clamped (the QFUSE path bypassed the finite helper)
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
// Group B still starts from the untouched original state. Apply A's
// already-rounded factors in temporal order in registers: no second
// K^T S dot, cross-wave reduction, exponentiation or delta evaluation.
// Both the 32-column split and 128-column generic mapping have a full
// Wave32 within each row group. Each wave supplies its own 32 K values.
__device__ __forceinline__ void gdn_replay_prefix(float (&s)[RPG], const float* hbuf, int C,
                                                   const float* log, int first, int h_k, int h_v,
                                                   int head, int qh, int rg, int col) {
#pragma unroll 1
    for (int t = 0; t < first; ++t) {
        const auto src = gdn_commit_log::prefix_words(t, C, h_k, h_v, head, qh, rg, col);
        const float key = __ldg(hbuf + src.key + (col & 31));
        const float g = __ldg(log + src.decay), d = __ldg(log + src.delta);
#pragma unroll
        for (int r = 0; r < RPG; ++r)
            s[r] = gdn_commit_log::apply(s[r], g, gdn_key_lane(key, r), d);
    }
}
#endif

template <bool ALL_OUT, bool Q, bool Record = false, bool Replay = false>
__global__ void STRATA_GDN_STEP_LB gdn_step_norm_multi_kernel(float* __restrict__ state,
                                                                     const float* __restrict__ hbuf, int C,
                                                                     const float* __restrict__ gate,
                                                                     const float* __restrict__ beta,
                                                                     const float* __restrict__ z,
                                                                     const float* __restrict__ gamma, float eps,
                                                                     float* __restrict__ y, int h_k, int h_v, int T,
                                                                     const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                     GdnQ81* __restrict__ xq, GdnGroups grp = {},
                                                                     float* __restrict__ commit_log = nullptr) {
    if (grp.n > 0) {   // group blockIdx.y - its slot's state and its rows of the window's buffers
        const int gi = blockIdx.y, f = grp.first[gi];
        state = grp.state[gi];
        hbuf += (size_t) f * C;
        gate += (size_t) f * h_v;
        beta += (size_t) f * h_v;
        z += (size_t) f * S * h_v;
        y += (size_t) f * S * h_v;
        T = grp.ntok[gi];
        n_keep = grp.keep[gi];
    }
    __shared__ __align__(16) float sk[2][S];
    __shared__ __align__(16) float sq[2][S];
    __shared__ __align__(16) float red_kv[RG][kGdnLdsStride];
    __shared__ __align__(16) float red_o[RG][kGdnLdsStride];
    __shared__ __align__(16) float wsum[S / 32];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) + sizeof(wsum) <= 65536u,
                  "gdn_step_norm_multi_kernel LDS exceeds 64 KiB");
    const int head = blockIdx.x;
    const int col = threadIdx.x;
    const int rg = threadIdx.y;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;             // q at [0, qk), k at [qk, 2qk), v at [2qk, ...)
    const int value_dim = S * h_v;
    // Rebase only the new specialization. Existing kernels retain their
    // original loop, output and two-strip indexing. The tail starts at
    // local row zero, but replay reads the unshifted producer prefix.
    static_assert(!Replay || (Record && ALL_OUT));
    const float* prefix_h = hbuf;
    const float* prefix_log = commit_log;
    const int prefix = t_out_begin;
    if constexpr (Replay) {
        hbuf += size_t(prefix) * C;
        gate += size_t(prefix) * h_v;
        beta += size_t(prefix) * h_v;
        y += size_t(prefix) * value_dim;
        z += size_t(prefix) * value_dim;
        commit_log += size_t(prefix) * gdn_commit_log::stride(h_v);
        T -= prefix;
        t_out_begin = 0;
    }
    const int n = ALL_OUT ? T : (n_keep ? *n_keep : T);
    if (n > 0 && col < (S >> 2)) {
        if (rg == 0) reinterpret_cast<float4*>(sk[0])[col] = __ldg(reinterpret_cast<const float4*>(hbuf + qk + qh * S) + col);
        else if (rg == 1 && (ALL_OUT || 0 >= t_out_begin))
            reinterpret_cast<float4*>(sq[0])[col] = __ldg(reinterpret_cast<const float4*>(hbuf + qh * S) + col);
    }
    const float gam = (rg == 0) ? __ldg(gamma + col) : 0.0f;
    const float inv_sqrt_s = rsqrtf((float) S);
    const size_t out_col_off = (size_t) head * S + col;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = ALL_OUT ? __ldg(&base[r * row_stride]) : base[r * row_stride];
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if constexpr (Replay) gdn_replay_prefix(s, prefix_h, C, prefix_log, prefix, h_k, h_v, head, qh, rg, col);
#endif
    if (n > 0) gdn_lds_barrier();
    const float* ht = hbuf;
    const float* gate_h = gate + head;
    const float* beta_h = beta + head;
    const float* z_col = z + out_col_off;
    float* y_col = y + out_col_off;
    for (int t = 0; t < n; ++t, ht += C, gate_h += h_v, beta_h += h_v, z_col += value_dim, y_col += value_dim) {
        const int cur = t & 1, nxt = (t + 1) & 1;
        const bool need_out = ALL_OUT || (t >= t_out_begin);
        if (t + 1 < n && col < (S >> 2)) {
            const float* ht_next = ht + C;
            const bool need_next = ALL_OUT || (t + 1 >= t_out_begin);
            if (rg == 0) reinterpret_cast<float4*>(sk[nxt])[col] = __ldg(reinterpret_cast<const float4*>(ht_next + qk + qh * S) + col);
            else if (rg == 1 && need_next)
                reinterpret_cast<float4*>(sq[nxt])[col] = __ldg(reinterpret_cast<const float4*>(ht_next + qh * S) + col);
        }
        const float g = __expf(__ldg(gate_h));
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[cur][rg * RPG + r], kv);
        red_kv[rg][col] = kv;
        gdn_lds_barrier();
        const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
        const float delta = (__ldg(ht + 2 * qk + out_col_off) - g * kv_col) * __ldg(beta_h);
        if constexpr (Record) {
            if (need_out && rg == 0) {
                commit_log[gdn_commit_log::delta_word(t, h_v, head, col)] = delta;
                if (col == 0) commit_log[gdn_commit_log::decay_word(t, h_v, head)] = g;
            }
        }
        if (!need_out) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            gdn_lds_barrier();
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[cur][rg * RPG + r] * delta);
            o = fmaf(s[r], sq[cur][rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        gdn_lds_barrier();
        float oc = 0.0f, sq_part = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * inv_sqrt_s;
            sq_part = oc * oc;
        }
        // every thread takes the shuffles, as the single-token kernel does: inside the `rg == 0` branch hipcc on
        // gfx1151 gave another rounding for 3% of the outputs (gdn_parity section 5 on Aurora)
        sq_part = vk_warp_sum_f32(sq_part);
        if (rg == 0 && (col & 31) == 0) wsum[col >> 5] = sq_part;
        gdn_lds_barrier();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const float scale = rsqrtf(ss / (float) S + eps);
            const float zz = __ldg(z_col);
            const float yv = oc * scale * gam * (1.0f / (1.0f + __expf(-zz)));
            *y_col = yv;
            if constexpr (Q) gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + out_col_off, yv);
        }
    }
    if (!ALL_OUT && n_keep != nullptr && n > 0) {
        int write_col = col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        asm volatile("" : "+v"(write_col));
#endif
        float* const wbase = state + ((size_t) (rg * RPG) * h_v + head) * S;
#pragma unroll
        for (int r = 0; r < RPG; ++r) wbase[r * row_stride + write_col] = s[r];
    }
}

// S25 (STRATA_GDN_SPLIT=1): the same recurrence with each head's 128 state columns over 4 blocks of 32 columns
// (128 threads: the same (column, row group) threads, each with the same 32 state rows), so 4x the blocks of
// gdn_step_norm_multi_kernel - which ran one 512-thread block per head (32 blocks) and read the 2 MB state of a layer
// at ~60 GB/s. Every column's arithmetic is the original's; the output norm, which needs all 128 columns of a head,
// moves to gdn_out_norm_kernel: this kernel leaves the unnormalized output `oc` in y and the second kernel sums the
// squares by the same warps (columns 32w..32w+31, the same butterfly) in the same order.
// S26: OUT = false (the commit, whose outputs nobody reads) drops the output reduction and its two barriers; the
// norm kernel below has the old kernel's code shape (S x RG threads, rg 0 holding oc), which makes it bitwise equal -
// the 128-thread version differed from the old kernel by 1 ulp in ~7% of the outputs.
constexpr int GS_COLS = 32;
template <bool Record, bool Replay = false>
__global__ void __launch_bounds__(GS_COLS * RG, 4) gdn_step_split_kernel(float* __restrict__ state,
                                                                      const float* __restrict__ hbuf, int C,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ y, int h_k, int h_v, int T,
                                                                      const int32_t* __restrict__ n_keep,
                                                                      int t_out_begin, float* __restrict__ commit_log = nullptr) {
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;                 // local column
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    // Rebase only the new specialization. Existing kernels retain their
    // original loop, output and two-strip indexing. The tail starts at
    // local row zero, but replay reads the unshifted producer prefix.
    static_assert(!Replay || (Record));
    const float* prefix_h = hbuf;
    const float* prefix_log = commit_log;
    const int prefix = t_out_begin;
    if constexpr (Replay) {
        hbuf += size_t(prefix) * C;
        gate += size_t(prefix) * h_v;
        beta += size_t(prefix) * h_v;
        y += size_t(prefix) * value_dim;
        commit_log += size_t(prefix) * gdn_commit_log::stride(h_v);
        T -= prefix;
        t_out_begin = 0;
    }
    const int n = n_keep ? *n_keep : T;
    if (n <= 0) return;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // Wave32 (gfx1101): each row-group is one Wave32 holding its own 32 K/Q elements.
    // Broadcast via v_readlane_b32 (0 LDS traffic for K/Q); double-buffered red_kv skips dead Q/o/barrier when t < t_out_begin.
    __shared__ __align__(16) float red_kv[2][RG][GS_COLS];
    __shared__ __align__(16) float red_o[RG][GS_COLS];
    const float inv_sqrt_s = rsqrtf((float) S);
    const float* hbuf_k = hbuf + qk + qh * S + tid;
    const float* hbuf_q = hbuf + qh * S + tid;
    const float* hbuf_v = hbuf + 2 * qk + head * S + col;
    const float* gate_h = gate + head;
    const float* beta_h = beta + head;
    float* y_col = y + head * S + col;
    float kn = __ldg(hbuf_k);
    float qn = (0 >= t_out_begin) ? __ldg(hbuf_q) : 0.0f;
    float vn = __ldg(hbuf_v);
    float gn = __ldg(gate_h);
    float bn = __ldg(beta_h);
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if constexpr (Replay) gdn_replay_prefix(s, prefix_h, C, prefix_log, prefix, h_k, h_v, head, qh, rg, col);
#endif
#pragma unroll 1
    for (int t = 0; t < n; ++t, y_col += value_dim) {
        const float key = kn, qry = qn, val = vn, g = __expf(gn), b = bn;
        if (t + 1 < n) {
            hbuf_k += C;
            hbuf_q += C;
            hbuf_v += C;
            gate_h += h_v;
            beta_h += h_v;
            kn = __ldg(hbuf_k);
            if (t + 1 >= t_out_begin) qn = __ldg(hbuf_q);
            vn = __ldg(hbuf_v);
            gn = __ldg(gate_h);
            bn = __ldg(beta_h);
        }
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], gdn_key_lane(key, r), kv);
        const int buf = t & 1;
        red_kv[buf][rg][lc] = kv;
        gdn_lds_barrier();
        const float kv_col = red_kv[buf][0][lc] + red_kv[buf][1][lc] + red_kv[buf][2][lc] + red_kv[buf][3][lc];
        const float delta = (val - g * kv_col) * b;
        if constexpr (Record) {
            if (t >= t_out_begin && rg == 0) {
                commit_log[gdn_commit_log::delta_word(t, h_v, head, col)] = delta;
                if (col == 0) commit_log[gdn_commit_log::decay_word(t, h_v, head)] = g;
            }
        }
        if (t < t_out_begin) {
#pragma unroll
            for (int r = 0; r < RPG; ++r)
                s[r] = fmaf(g, s[r], gdn_key_lane(key, r) * delta);
            continue;
        }
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], gdn_key_lane(key, r) * delta);
            o = fmaf(s[r], gdn_key_lane(qry, r), o);
        }
        red_o[rg][lc] = o;
        gdn_lds_barrier();
        if (rg == 0)
            *y_col = (red_o[0][lc] + red_o[1][lc] + red_o[2][lc] + red_o[3][lc]) * inv_sqrt_s;
    }
    if (n_keep != nullptr) {
        int write_col = col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
        asm volatile("" : "+v"(write_col));
#endif
        float* const wbase = state + ((size_t) (rg * RPG) * h_v + head) * S;
#pragma unroll
        for (int r = 0; r < RPG; ++r) wbase[r * row_stride + write_col] = s[r];
    }
#else
    __shared__ __align__(16) float sk[S];
    __shared__ __align__(16) float sq[S];
    __shared__ __align__(16) float red[RG][GS_COLS];
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        gdn_lds_barrier();
        if (tid < S) { sk[tid] = ht[qk + qh * S + tid]; sq[tid] = ht[qh * S + tid]; }
        gdn_lds_barrier();
        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        gdn_lds_barrier();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        gdn_lds_barrier();
        red[rg][lc] = o;
        gdn_lds_barrier();
        if (rg == 0 && t >= t_out_begin)
            y[(size_t) t * value_dim + head * S + col] =
                (red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc]) * rsqrtf((float) S);
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
#endif
}


// S26: the state-only replay (the commit) with its per-token inputs prefetched - gate, beta and the v column of every
// row up front, the next row's k / q while the current one computes. The arithmetic and its order are
// gdn_step_split_kernel<false>'s (gfx1151 harness: state bitwise equal; 44.5 -> 39.1 us at 1 row, 47.4 -> 40.5 at 2,
// 53.8 -> 42.9 at 4, h_v 48). With outputs the prefetch lost (register pressure), so the window keeps the plain split.
template<int MAXT>
__global__ void __launch_bounds__(GS_COLS * RG, 4) gdn_state_replay_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ hbuf, int C,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta, int h_k,
                                                                        int h_v, int T, const int32_t* __restrict__ n_keep) {
    const int n = n_keep ? *n_keep : T;
    if (n <= 0 || n > MAXT) return;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // Wave32 (gfx1101): broadcast K within each Wave32 via v_readlane_b32 (zero sk/sq LDS, zero dead Q/o work),
    // prefetching one step ahead to keep VGPR footprint low across all MAXT replay steps; bit-exact state.
    if (n_keep != nullptr) {
        gdn_rolling_state(state, hbuf, C, gate, beta, h_k, h_v, n);
    }
#else
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS;
    const int lc = threadIdx.x;
    const int col = c0 + lc;
    const int rg = threadIdx.y;
    const int tid = rg * GS_COLS + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    __shared__ __align__(16) float sk[S];
    __shared__ __align__(16) float sq[S];
    __shared__ __align__(16) float red[RG][GS_COLS];
    float gv[MAXT], bv[MAXT], vv[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t < n) {
            gv[t] = gate[(size_t) t * h_v + head];
            bv[t] = beta[(size_t) t * h_v + head];
            vv[t] = hbuf[(size_t) t * C + 2 * qk + head * S + col];
        }
    }
    float kn = 0.0f, qn = 0.0f;
    if (n > 0) { kn = hbuf[qk + qh * S + tid]; qn = hbuf[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
#pragma unroll
    for (int t = 0; t < MAXT; ++t) {
        if (t >= n) break;
        gdn_lds_barrier();
        sk[tid] = kn; sq[tid] = qn;
        gdn_lds_barrier();
        if (t + 1 < n) {
            const float* hn = hbuf + (size_t) (t + 1) * C;
            kn = hn[qk + qh * S + tid]; qn = hn[qh * S + tid];
        }
        const float g = __expf(gv[t]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][lc] = kv;
        gdn_lds_barrier();
        const float kv_col = red[0][lc] + red[1][lc] + red[2][lc] + red[3][lc];
        const float delta = (vv[t] - g * kv_col) * bv[t];
        float o = 0.0f;   // unused: kept because the measured code had it (without it: 51 us instead of 39 at 1 row)
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        (void) o;
    }
    if (n_keep != nullptr && n > 0) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
    }
#endif
}
// y = oc * rsqrt(mean(oc^2) + eps) * gamma * sigmoid(z) per head and token: gdn_step_norm_multi_kernel's tail with its
// code shape (S x RG threads; rg 0 holds oc, the other row groups contribute 0 to wsum), reading oc from y
template<bool Q>
__global__ void STRATA_GDN_OUT_LB gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                             float eps, float* __restrict__ y, int h_v, int T,
                                                             const int32_t* __restrict__ n_keep, int t_out_begin,
                                                             GdnQ81* __restrict__ xq) {
    __shared__ __align__(16) float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    sq_part = vk_warp_sum_f32(sq_part);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    gdn_lds_barrier();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

// Opt-in STRATA_GDN_VERIFY_RDNA3=1 (Delta-KLD=0): 128-thread (4 Wave32) gdn_out_norm eliminating 75% idle waves.
template<bool Q>
__global__ void __launch_bounds__(S, 4) gdn_out_norm_128_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                                float eps, float* __restrict__ y, int h_v, int T,
                                                                const int32_t* __restrict__ n_keep, int t_out_begin,
                                                                GdnQ81* __restrict__ xq) {
    __shared__ __align__(16) float wsum[S / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    const size_t idx = (size_t) t * value_dim + head * S + col;
    const float oc = y[idx];
    float sq_part = __fmaf_rn(oc, oc, vk_shfl_xor_f32<16>(__fmul_rn(oc, oc)));
    sq_part = __fadd_rn(sq_part, vk_shfl_xor_f32<8>(sq_part));
    sq_part = __fadd_rn(sq_part, vk_shfl_xor_f32<4>(sq_part));
    sq_part = __fadd_rn(sq_part, vk_shfl_xor_f32<2>(sq_part));
    sq_part = __fadd_rn(sq_part, vk_shfl_xor_f32<1>(sq_part));
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    gdn_lds_barrier();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = __ldg(z + idx);
    const float yv = oc * scale * __ldg(gamma + col) * (1.0f / (1.0f + __expf(-zz)));
    y[idx] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}

}  // namespace

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        t_begin < 0 || (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

// BW-DENSE STRATA_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -1) {
        v = (vk_parse_env_int("STRATA_SMALL_UNR", 0) >> 1) & 1;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

static bool gdn_verify_rdna3_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -1) {
        v = env_eq1("STRATA_GDN_VERIFY_RDNA3") ? 1 : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || !x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta ||
        channels <= 0 || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd <= 0 || n_embd % 8 != 0 ||
        h_v <= 0 || (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 3) / 4;
    const unsigned grid = (unsigned) (ab_blocks + conv_blocks * n_tok);
    const int fast = gdn_ab_fast();
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 7: case 8: gdn_conv_ab_kernel<kVerifyNarrowT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        default: gdn_conv_ab_kernel<kVerifyMaxT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
    }
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    if (!history || !qkv || !n_keep || channels <= 0) return;
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream,
                       const float* commit_log, bool* used_log) {
    if (used_log) *used_log = false;
#if !defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906)
    (void) commit_log;
#endif
    // Cheap parameter / zero-work guards before reading environment variables.
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (!state || !qkv || !h || !gate || !beta || conv_channels <= 0 || n_layers <= 0 || n_layers > 65535 ||
        n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr || h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    // #12091: opt in to batching state-only replay under GDN_SPLIT too. The
    // fork's existing rolling HIP path and explicit per-layer diagnostics win.
    const bool force_split_per_layer = gdn_split_env() && !env_eq1("STRATA_GDN_SPLIT_BATCH");
    // On RDNA3/4 HIP, rolling commit already supersedes gdn_state_replay_kernel, so allow batched all-layer commit
    // (including fused conv-history) even when STRATA_GDN_SPLIT=1 is active.
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    const bool rolling = gdn_rolling_env();
    const bool per_layer = rolling ? ((!gdn_split_env() && !gdn_commit_split_env()) || gdn_dbg_env())
                                   : (force_split_per_layer || !gdn_commit_split_env() || gdn_dbg_env());
#else
    const bool per_layer = force_split_per_layer || !gdn_commit_split_env() || gdn_dbg_env();
#endif
    if (per_layer) return false;
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (rolling && gdn_rolling_env<true>() &&
        gdn_rolling::can_fuse(state, state_stride, conv_off, qkv, qkv_stride, h, h_stride, gate, beta, gb_stride,
                              conv_channels, h_k, h_v, n_max, n_layers, n_keep)) {
        const int64_t words = n_max * int64_t(gdn_commit_log::stride(h_v));
        const auto span = gdn_rolling::span(commit_log, n_layers, words, words);
        if (span.separate(gdn_rolling::span(state, n_layers, state_stride, conv_off + 3LL * conv_channels)) &&
            span.separate(gdn_rolling::span(qkv, n_layers, qkv_stride, int64_t(n_max) * conv_channels)) &&
            span.separate(gdn_rolling::span(h, n_layers, h_stride, int64_t(n_max) * conv_channels)) &&
            span.separate(gdn_rolling::span(n_keep, 1, 1, 1))) {
            gdn_recorded_commit_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
                state, state_stride, conv_off, qkv, qkv_stride, h, h_stride, conv_channels, commit_log,
                h_k, h_v, n_keep, n_max);
            check("gdn_recorded_commit");
            if (used_log) *used_log = true;
            return true;
        }
        gdn_fused_commit_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, state_stride, conv_off, qkv, qkv_stride, h, h_stride, conv_channels, gate, beta, gb_stride,
            h_k, h_v, n_keep, n_max);
        check("gdn_fused_commit");
        return true;
    }
#endif
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (rolling) {
        gdn_rolling_commit_kernel<true><<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, state_stride, h, h_stride, conv_channels, gate, beta, gb_stride, h_k, h_v, n_keep, n_max);
    } else
#endif
    {
        gdn_step_commit_layers_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
            state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
            n_keep);
    }
    check("gdn_commit_layers");
    return true;
}

void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta ||
        n_embd <= 0 || n_embd % 8 != 0 || h_v <= 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    const unsigned blocks = (unsigned) ((2 * h_v + kGdnAbRowsPerBlock - 1) / kGdnAbRowsPerBlock);
    const unsigned threads = (unsigned) (32 * kGdnAbRowsPerBlock);
    const int fast = gdn_ab_fast();
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        case 7: case 8: gdn_ab_multi_kernel<kVerifyNarrowT, false><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
        default: gdn_ab_multi_kernel<kVerifyMaxT, false><<<blocks, threads, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, fast); break;
    }
    check("gdn_ab_multi");
}

void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream) {
    if (groups.n < 1 || groups.n > 8 || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
    if (commit)
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    else
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

static void gdn_launch_out_norm(const float* z, const float* gamma, float eps, float* y, int h_v, int n_tok,
                                const int32_t* n_keep, int t_out_begin, GdnQ81* xq, cudaStream_t stream) {
    if (h_v <= 0 || n_tok <= t_out_begin) return;
    const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
    const bool gdn_verify_rdna3 = gdn_verify_rdna3_env();
    if (gdn_verify_rdna3) {
        if (xq) gdn_out_norm_128_kernel<true><<<ng, S, 0, stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
        else gdn_out_norm_128_kernel<false><<<ng, S, 0, stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
    } else {
        if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
        else gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
}

#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
void gdn_commit_log::step_tail(float* state, const float* h, int channels, const float* gate, const float* beta,
                               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int tokens,
                               void* stream, int first, void* xq_out, float* log) {
    const bool split = gdn_split_env();
    if (!state || !h || !gate || !beta || !z || !gamma || !y || !log || h_k <= 0 || h_v <= 0 || h_v % h_k ||
        channels < S * (2LL * h_k + h_v) || tokens < 2 || tokens > (split ? kVerifyMaxT : kVerifyLongT) ||
        first != prefix_rows(true, 2, tokens)) {
        std::fprintf(stderr, "gdn_commit_log::step_tail: invalid replay arguments\n");
        std::exit(1);
    }
    auto* xq = static_cast<GdnQ81*>(xq_out);
    cudaStream_t st = (cudaStream_t) stream;
    if (split && tokens - first >= 2) {
        gdn_step_split_kernel<true, true><<<dim3(h_v, S / GS_COLS), dim3(GS_COLS, RG), 0, st>>>(
            state, h, channels, gate, beta, y, h_k, h_v, tokens, nullptr, first, log);
        gdn_launch_out_norm(z, gamma, eps, y, h_v, tokens, nullptr, first, xq, st);
    } else {
        const dim3 block(S, RG);
        if (xq) gdn_step_norm_multi_kernel<true, true, true, true><<<h_v, block, 0, st>>>(
            state, h, channels, gate, beta, z, gamma, eps, y, h_k, h_v, tokens, nullptr, first, xq, {}, log);
        else gdn_step_norm_multi_kernel<true, false, true, true><<<h_v, block, 0, st>>>(
            state, h, channels, gate, beta, z, gamma, eps, y, h_k, h_v, tokens, nullptr, first, nullptr, {}, log);
    }
    check("gdn replayed-prefix tail");
}
#endif

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out, float* commit_log) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the STRATA_GDN_SPLIT ones hold kVerifyMaxT per thread
    const bool split = gdn_split_env();
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k || n_tok < 1 ||
        t_out_begin < 0 || n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
    const bool commit_only = (n_keep != nullptr && t_out_begin >= n_tok);
    const bool commit_split = commit_only ? gdn_commit_split_env() : false;
    const bool dbg = commit_only ? gdn_dbg_env() : false;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    // Only supersede state-only split and commit-split kernels. A null
    // keep, debug mode, output windows and group batches retain their path.
    if (commit_only && gdn_rolling_env() && (split || commit_split) && !dbg) {
        gdn_rolling_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, 0, h, 0, conv_channels, gate, beta, 0, h_k, h_v, n_keep, n_tok);
        check("gdn_rolling_commit");
        return;
    }
#endif
    // S26: the split runs where it is faster (gfx1151 harness, h_v 48: the commit 8-19% per call; a window of 2+ rows
    // 3-13%; one row: no gain, the old kernel stays) - bitwise equal in every case
    if (split && (t_out_begin >= n_tok || n_tok - t_out_begin >= 2)) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        if (t_out_begin >= n_tok) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                gdn_state_replay_kernel<kVerifyMaxT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
                gdn_state_replay_kernel<kVerifyNarrowT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else {
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
            if (commit_log && !n_keep)
                gdn_step_split_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin, commit_log);
            else
#endif
                gdn_step_split_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            gdn_launch_out_norm(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq, (cudaStream_t) stream);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    if (commit_only && commit_split) {
        if (dbg) gdn_step_commit_kernel<true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (commit_log && !n_keep) {
        // The generic producer must cover T=1 and a final split group
        // of one row too; its factors always index the entire window.
        if (xq && all_out) gdn_step_norm_multi_kernel<true, true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq, {}, commit_log);
        else if (all_out) gdn_step_norm_multi_kernel<true, false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr, {}, commit_log);
        else if (xq) gdn_step_norm_multi_kernel<false, true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, t_out_begin, xq, {}, commit_log);
        else gdn_step_norm_multi_kernel<false, false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, t_out_begin, nullptr, {}, commit_log);
        check("gdn_step_norm_multi (commit log)");
        return;
    }
#else
    (void) commit_log;
#endif
    if (xq && t_out_begin < n_tok) {
        if (all_out) gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        else gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
    } else if (all_out) {
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}
