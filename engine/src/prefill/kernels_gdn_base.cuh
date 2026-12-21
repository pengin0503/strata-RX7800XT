// Split module from engine/src/prefill/kernels.cu: GDN gates, conv/L2, and base recurrence kernels.
// Optimized for AMD RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 KiB LDS/CU, 64 MiB MALL, ROCm 10.2 / HIP) with NVIDIA CUDA paths preserved.
#pragma once

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "kernels_gdn_base.cuh requires RDNA3 Wave32");
#endif
static_assert(S == 128 && S % 32 == 0, "kernels_gdn_base.cuh: expected S == 128 for RX 7800 XT Wave32 layout");

// ---------------------------------------------------------------- GDN
// Wave s11p37: finite-guarded exp/SiLU/rsqrt helpers for active gfx1101 GDN base kernels.
__device__ __forceinline__ float gdn_base_safe_exp(float x) {
    if (!isfinite(x)) return 0.0f;
    return __expf(fminf(fmaxf(x, -80.0f), 80.0f));
}
__device__ __forceinline__ float gdn_base_safe_silu(float s) {
    if (!isfinite(s) || s <= -80.0f) return 0.0f;
    if (s >= 80.0f) return s;
    return s / (1.0f + __expf(-s));
}
__device__ __forceinline__ float gdn_base_safe_rsqrt(float ss, float eps) {
    const float d = ss + fmaxf(eps, 1e-12f);
    return (d > 0.0f && isfinite(d)) ? rsqrtf(d) : 0.0f;
}
struct GdnGatePair { float gate, beta; };
__device__ __forceinline__ GdnGatePair gdn_make_gate(const float* ab, const float* dt, const float* ssm_a,
                                                   int64_t t, int h) {
    const float v = ab[t * (int64_t) (2 * HV) + h] + dt[h];
    const float sp = !isfinite(v) ? 0.0f : (v > 20.0f ? v : (v < -80.0f ? 0.0f : log1pf(__expf(v))));
    return {sp * ssm_a[h],
            sigm(ab[t * (int64_t) (2 * HV) + HV + h])};
}
__device__ __forceinline__ void gdn_gate_at(const float* ab, const float* dt, const float* ssm_a,
                                           float* gate, float* beta, int64_t i) {
    const auto value = gdn_make_gate(ab, dt, ssm_a, i / HV, int(i % HV));
    gate[i] = value.gate;
    beta[i] = value.beta;
}

__global__ void __launch_bounds__(256, 4) gdn_gates_kernel(const float* __restrict__ ab, const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int64_t T) {
    if (T <= 0 || !ab || !dt || !ssm_a || !gate || !beta) return;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * (int64_t) HV) return;
    gdn_gate_at(ab, dt, ssm_a, gate, beta, i);
}

// One thread per channel, walks the chunk; then a second kernel normalises.
__global__ void __launch_bounds__(128, 4) gdn_conv_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                          const float* __restrict__ w, float* __restrict__ h,
                                                          int64_t T) {
    if (T <= 0 || !hist || !qkv || !w || !h) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2];
    const float4 wf = *reinterpret_cast<const float4*>(w + c * 4);
    const float w0 = wf.x, w1 = wf.y, w2 = wf.z, w3 = wf.w;
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = gdn_base_safe_silu(s);
        v0 = v1; v1 = v2; v2 = x;
    }
    hist[c * 3] = v0; hist[c * 3 + 1] = v1; hist[c * 3 + 2] = v2;
}

// C-3: the same 4-tap causal conv, tiled over tokens: thread (c, tile) reads its tile's 3 predecessors from the
// chunk (or the history before it) instead of carrying them - the conv reads inputs, not its own outputs, so the
// tiles are independent. The same expression per element (so the same bits); the history is written afterwards.
constexpr int CONV_TILE = 64;
__global__ void __launch_bounds__(128, 4) gdn_conv_tiled_kernel(const float* __restrict__ hist,
                                                                const float* __restrict__ qkv,
                                                                const float* __restrict__ w, float* __restrict__ h,
                                                                int64_t T) {
    if (T <= 0 || !hist || !qkv || !w || !h) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float4 wf = *reinterpret_cast<const float4*>(w + c * 4);
    const float w0 = wf.x, w1 = wf.y, w2 = wf.z, w3 = wf.w;
    for (int64_t t = t0; t < t1; ++t) {
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = gdn_base_safe_silu(s);
        v0 = v1; v1 = v2; v2 = x;
    }
}

// Aurora (S23, opt-in STRATA_GDN_CONVL2=1): gdn_conv_tiled_kernel with gdn_l2_kernel folded in.  A block's 128 threads
// (4 Wave32 waves) are the 128 channels of one head, so for the q / k heads (block < 2 HK) the norm's sum of squares is
// the block's: the same warp_sum, the same four partials added in the same order, the same v * gdn_base_safe_rsqrt(ss, eps) on the
// same stored value. This version rereads h for both the reduction and the final store (16 tokens per round).
__global__ void __launch_bounds__(128, 4) gdn_conv_l2_kernel(const float* __restrict__ hist,
                                                             const float* __restrict__ qkv,
                                                             const float* __restrict__ w, float* __restrict__ h,
                                                             int64_t T, float eps) {
    if (T <= 0 || !hist || !qkv || !w || !h) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float4 wf = *reinterpret_cast<const float4*>(w + c * 4);
    const float w0 = wf.x, w1 = wf.y, w2 = wf.z, w3 = wf.w;
    for (int64_t t = t0; t < t1; ++t) {   // gdn_conv_tiled_kernel's loop, verbatim
        const float x = qkv[t * C + c];
        const float s = v0 * w0 + v1 * w1 + v2 * w2 + x * w3;
        h[t * C + c] = gdn_base_safe_silu(s);
        v0 = v1; v1 = v2; v2 = x;
    }
    if (blockIdx.x >= 2 * HK) return;   // v channels: no norm
    __shared__ __align__(16) float part[16][4];
    for (int64_t tb = t0; tb < t1; tb += 16) {
        const int n = (int) (t1 - tb < 16 ? t1 - tb : 16);
        for (int j = 0; j < n; ++j) {   // (each thread reads back its own stored value)
            const float v = h[(tb + j) * C + c];
            // gdn_l2_kernel as the compiler built it: the first xor step adds the partner's rounded square to an
            // unrounded own one (an fma), the other steps are plain adds - spelled out so no contraction can differ
            float sq = __fmaf_rn(v, v, warp_xor_f32<16>(__fmul_rn(v, v)));
            sq = __fadd_rn(sq, warp_xor_f32<8>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<4>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<2>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<1>(sq));
            if ((threadIdx.x & 31) == 0) part[j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
        for (int j = 0; j < n; ++j) {
            const float ss = part[j][0] + part[j][1] + part[j][2] + part[j][3];
            h[(tb + j) * C + c] = h[(tb + j) * C + c] * gdn_base_safe_rsqrt(ss, eps);
        }
        if (tb + 16 < t1) __syncthreads();
    }
}

#if defined(__HIPCC__) && defined(__linux__)
// Same 64-token ownership and causal halo as CONVL2=1, but retain each
// eight-token strip of SiLU results until the four Wave32 sums arrive.
// Alternating buffers let the next strip fill while peers read the last;
// the next barrier retires those reads before the same buffer is reused.
__global__ void __launch_bounds__(128, 4) gdn_conv_reg_l2_kernel(
        const float* __restrict__ hist, const float* __restrict__ qkv,
        const float* __restrict__ w, float* __restrict__ h, int64_t T, float eps) {
    constexpr int strip = 8;
    static_assert(CONV_TILE % strip == 0);
    if (T <= 0 || !hist || !qkv || !w || !h) return;
    const int c = blockIdx.x * S + threadIdx.x;
    if (c >= C) return;
    const int64_t t0 = (int64_t) blockIdx.y * CONV_TILE;
    if (t0 >= T) return;
    const int64_t t1 = t0 + CONV_TILE < T ? t0 + CONV_TILE : T;
    auto input = [&](int64_t t) -> float { return t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)]; };
    float v0 = input(t0 - 3), v1 = input(t0 - 2), v2 = input(t0 - 1);
    const float4 wf = *reinterpret_cast<const float4*>(w + c * 4);
    auto silu = [&](float x) -> float {
        // Match CONVL2=1's gfx1101 contraction: tap 1 is rounded
        // first. Unrolling the ordinary expression reverses taps 0/1.
        const float s01 = __fmaf_rn(v0, wf.x, __fmul_rn(v1, wf.y));
        const float s = __fmaf_rn(x, wf.w, __fmaf_rn(v2, wf.z, s01));
        v0 = v1; v1 = v2; v2 = x;
        return gdn_base_safe_silu(s);
    };
    if (blockIdx.x >= 2 * HK) {
        for (int64_t t = t0; t < t1; ++t) h[t * C + c] = silu(qkv[t * C + c]);
        return;
    }
    __shared__ __align__(16) float part[2][strip][4];
    int b = 0;
    for (int64_t tb = t0; tb < t1; tb += strip, b ^= 1) {
        float val[strip];
#pragma unroll
        for (int j = 0; j < strip; ++j) {
            // Clamp only the final strip's (never stored) padding. This
            // keeps eight independent QKV loads available to the scheduler.
            const int64_t t = tb + j < t1 ? tb + j : t1 - 1;
            const float v = silu(qkv[t * C + c]);
            val[j] = v;
            float sq = __fmaf_rn(v, v, warp_xor_f32<16>(__fmul_rn(v, v)));
            sq = __fadd_rn(sq, warp_xor_f32<8>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<4>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<2>(sq));
            sq = __fadd_rn(sq, warp_xor_f32<1>(sq));
            if ((threadIdx.x & 31) == 0) part[b][j][threadIdx.x >> 5] = sq;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < strip; ++j) {
            if (tb + j >= t1) break;
            const float ss = part[b][j][0] + part[b][j][1] + part[b][j][2] + part[b][j][3];
            h[(tb + j) * C + c] = val[j] * gdn_base_safe_rsqrt(ss, eps);
        }
    }
}
#endif

// STRATA_GDN_CONVL2=2: the conv, SiLU and q / k L2 norm in ONE pass, a Wave32 wave per (head, run of CONVW_TOK tokens):
// a lane owns four consecutive channels of the head's 128 (a float4 each way), walks the tokens keeping the three
// previous inputs in registers, and the head's sum of squares is one 5-step Wave32 reduction a token - no LDS,
// no barrier, h written once, normalised.
constexpr int CONVW_TOK = 32;
__global__ void __launch_bounds__(128, 4) gdn_conv_w_kernel(const float* __restrict__ hist,
                                                            const float* __restrict__ qkv,
                                                            const float* __restrict__ w, float* __restrict__ h,
                                                            int64_t T, float eps) {
    if (T <= 0 || !hist || !qkv || !w || !h) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t tb = ((int64_t) blockIdx.y * 4 + warp) * CONVW_TOK;
    if (tb >= T) return;
    const int64_t te = tb + CONVW_TOK < T ? tb + CONVW_TOK : T;
    const int c0 = blockIdx.x * 128 + lane * 4;
    if (c0 + 3 >= C) return;
    const bool norm = blockIdx.x < 2 * HK;   // q / k heads
    float4 wr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) wr[i] = *reinterpret_cast<const float4*>(w + (c0 + i) * 4);
    float4 p0, p1, p2;   // inputs t - 3, t - 2, t - 1
    auto input = [&](int64_t t) -> float4 {
        if (t >= 0) return *reinterpret_cast<const float4*>(qkv + t * C + c0);
        return make_float4(hist[(c0 + 0) * 3 + (int) (t + 3)], hist[(c0 + 1) * 3 + (int) (t + 3)],
                           hist[(c0 + 2) * 3 + (int) (t + 3)], hist[(c0 + 3) * 3 + (int) (t + 3)]);
    };
    p0 = input(tb - 3); p1 = input(tb - 2); p2 = input(tb - 1);
#pragma unroll 4
    for (int64_t t = tb; t < te; ++t) {
        const float4 x = *reinterpret_cast<const float4*>(qkv + t * C + c0);
        const float xv[4] = {x.x, x.y, x.z, x.w}, a0[4] = {p0.x, p0.y, p0.z, p0.w}, a1[4] = {p1.x, p1.y, p1.z, p1.w},
                    a2[4] = {p2.x, p2.y, p2.z, p2.w};
        float o[4];
        float sq = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float s = a0[i] * wr[i].x + a1[i] * wr[i].y + a2[i] * wr[i].z + xv[i] * wr[i].w;
            o[i] = gdn_base_safe_silu(s);
            sq = fmaf(o[i], o[i], sq);
        }
        if (norm) {
            sq = warp_sum(sq);
            const float rn = gdn_base_safe_rsqrt(sq, eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) o[i] *= rn;
        }
        *reinterpret_cast<float4*>(h + t * C + c0) = make_float4(o[0], o[1], o[2], o[3]);
        p0 = p1; p1 = p2; p2 = x;
    }
}

// The history after the chunk: its last three inputs (the older history where the chunk is shorter than 3).
__global__ void __launch_bounds__(128, 4) gdn_conv_hist_kernel(float* __restrict__ hist,
                                                               const float* __restrict__ qkv, int64_t T) {
    if (T <= 0 || !hist || !qkv) return;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        v[k] = t >= 0 ? qkv[t * C + c] : hist[c * 3 + (int) (t + 3)];
    }
    hist[c * 3] = v[0]; hist[c * 3 + 1] = v[1]; hist[c * 3 + 2] = v[2];
}

__global__ void __launch_bounds__(S, 4) gdn_l2_kernel(float* __restrict__ h, float eps) {
    // block (t, head) over the 32 q/k heads, 128 threads (4 Wave32 waves)
    if (!h || (int) blockIdx.x >= 2 * HK) return;
    const int64_t t = blockIdx.y;
    const int head = blockIdx.x;
    float* x = h + t * C + head * S;
    const float v = x[threadIdx.x];
    const float sq = warp_sum(v * v);
    __shared__ __align__(16) float part[4];
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    __syncthreads();
    const float ss = part[0] + part[1] + part[2] + part[3];
    x[threadIdx.x] = v * gdn_base_safe_rsqrt(ss, eps);
}

constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;  // value columns per block kernel / blocks per head
static_assert(CB == 32 && (CB * RG) % 32 == 0 && NCB > 0 && RPG > 0, "kernels_gdn_base.cuh: Wave32 column split invariants");
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
// v100/gdn-chunk: warp-local reductions (Volta sm_70, bit-exact vs gdn_rec_cols_pipe_kernel).
__global__ void __launch_bounds__(S) gdn_rec_cols_warp_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                             const float* __restrict__ gate,
                                                             const float* __restrict__ beta,
                                                             float* __restrict__ oc_out, int64_t T) {
    if (T <= 0 || !state || !h || !gate || !beta || !oc_out) return;
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int col = cb * CB + w * 8 + (l & 7);
    const int rg = l >> 3;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const unsigned full = 0xffffffffu;
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        const float* krow = ht + HK * S + qh * S + rg * RPG;
        const float* qrow = ht + qh * S + rg * RPG;
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], krow[r], kv);
        float p0 = __shfl_sync(full, kv, (l & 7));
        float p1 = __shfl_sync(full, kv, (l & 7) + 8);
        float p2 = __shfl_sync(full, kv, (l & 7) + 16);
        float p3 = __shfl_sync(full, kv, (l & 7) + 24);
        const float kv_col = ((p0 + p1) + p2) + p3;
        const float g = gdn_base_safe_exp(gate[t * HV + head]);
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], krow[r] * delta);
            o = fmaf(s[r], qrow[r], o);
        }
        float q0 = __shfl_sync(full, o, (l & 7));
        float q1 = __shfl_sync(full, o, (l & 7) + 8);
        float q2 = __shfl_sync(full, o, (l & 7) + 16);
        float q3 = __shfl_sync(full, o, (l & 7) + 24);
        oc_out[(size_t) t * rs + (size_t) head * S + col] = (((q0 + q1) + q2) + q3) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#endif

__global__ void __launch_bounds__(S * RG, 2) gdn_rec_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                            const float* __restrict__ gate,
                                                            const float* __restrict__ beta, const float* __restrict__ z,
                                                            const float* __restrict__ gamma, float eps,
                                                            float* __restrict__ y, uint16_t* __restrict__ y16, int64_t T,
                                                            int64_t ld16) {
    __shared__ __align__(16) float sk[S], sq[S], red[RG][S], red_o[RG][S], wsum[16];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red) + sizeof(red_o) + sizeof(wsum) <= 65536u,
                  "gdn_rec_kernel LDS exceeds gfx1101 64 KiB/CU budget");
    if (T <= 0 || !state || !h || !gate || !beta || !z || !gamma || !y || !y16) return;
    const int head = blockIdx.x, col = threadIdx.x, rg = threadIdx.y, tid = rg * S + col;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float g_col = gamma[col];
    const float rs_s = rsqrtf((float) S);
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        if (t > 0) __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = gdn_base_safe_exp(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][col] = kv;
        __syncthreads();
        const float kv_col = red[0][col] + red[1][col] + red[2][col] + red[3][col];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][col] = o;
        __syncthreads();
        float oc = 0.0f, sp = 0.0f;
        if (rg == 0) {
            oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rs_s;
            sp = oc * oc;
        }
        sp = warp_sum(sp);
        if ((tid & 31) == 0) wsum[tid >> 5] = sp;
        __syncthreads();
        if (rg == 0) {
            const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
            const size_t y_off = (size_t) t * rs + (size_t) head * S + col;
            const float v = oc * rsqrtf(ss / (float) S + eps) * g_col * sigm(z[y_off]);
            y[y_off] = v;
            y16[(size_t) t * (size_t) ld16 + (size_t) head * S + col] = hf(v);
        }
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// D-2: the recurrence with the value columns split over 4 blocks per head (4x the blocks of the kernel above, a
// quarter of its threads per __syncthreads), and the output norm - the only step that couples the head's columns -
// in its own kernel. Per column the same arithmetic in the same order: the same bits.
__global__ void __launch_bounds__(CB * RG, 4) gdn_rec_cols_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                  const float* __restrict__ gate,
                                                                  const float* __restrict__ beta,
                                                                  float* __restrict__ oc_out, int64_t T) {
    __shared__ __align__(16) float sk[S], sq[S], red[RG][CB], red_o[RG][CB];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red) + sizeof(red_o) <= 65536u,
                  "gdn_rec_cols_kernel LDS exceeds gfx1101 64 KiB/CU budget");
    if (T <= 0 || !state || !h || !gate || !beta || !oc_out) return;
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float rs_s = rsqrtf((float) S);
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        if (t > 0) __syncthreads();
        if (tid < S) { sq[tid] = ht[qh * S + tid]; sk[tid] = ht[HK * S + qh * S + tid]; }
        __syncthreads();
        const float g = gdn_base_safe_exp(gate[t * HV + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        red[rg][c] = kv;
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (ht[2 * HK * S + head * S + col] - g * kv_col) * beta[t * HV + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        red_o[rg][c] = o;
        __syncthreads();
        if (rg == 0) oc_out[(size_t) t * rs + (size_t) head * S + col] = (red_o[0][c] + red_o[1][c] + red_o[2][c] + red_o[3][c]) * rs_s;
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// gdn_rec_cols_kernel with the next token's inputs (q/k rows, v, gate, beta) loaded into registers while this token
// computes (software pipelining).  The same arithmetic in the same order: the same bits, and the same CB-column split.
// STRATA_GDN_PIPELINE=0: gdn_rec_cols_kernel.
__global__ void __launch_bounds__(CB * RG, 4) gdn_rec_cols_pipe_kernel(float* __restrict__ state,
                                                                       const float* __restrict__ h,
                                                                       const float* __restrict__ gate,
                                                                       const float* __restrict__ beta,
                                                                       float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;   // threads, q/k rows loaded per thread
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))&& !defined(STRATA_HIP_GFX906)
    constexpr bool kWave32Readlane = (CB == 32 && RG == 4 && LPT == 1 && RPG == 32);
#else
    constexpr bool kWave32Readlane = false;
#endif
    __shared__ __align__(16) float sk[kWave32Readlane ? 1 : S];
    __shared__ __align__(16) float sq[kWave32Readlane ? 1 : S];
    __shared__ __align__(16) float red[RG][CB];
    __shared__ __align__(16) float red_o[RG][CB];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red) + sizeof(red_o) <= 65536u,
                  "gdn_rec_cols_pipe_kernel LDS exceeds gfx1101 64 KiB/CU budget");
    if (T <= 0 || !state || !h || !gate || !beta || !oc_out) return;
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    const float rs_s = rsqrtf((float) S);
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        if constexpr (!kWave32Readlane) {
            if (t > 0) STRATA_HIP_LDS_BARRIER();
#pragma unroll
            for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
            STRATA_HIP_LDS_BARRIER();
        }
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            float kr;
            if constexpr (kWave32Readlane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                kr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ck[0]), r));
#else
                kr = 0.0f;
#endif
            } else {
                kr = sk[rg * RPG + r];
            }
            kv = fmaf(s[r], kr, kv);
        }
        red[rg][c] = kv;
        STRATA_HIP_LDS_BARRIER();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            float kr, qr;
            if constexpr (kWave32Readlane) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
                kr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(ck[0]), r));
                qr = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(cq[0]), r));
#else
                kr = 0.0f;
                qr = 0.0f;
#endif
            } else {
                kr = sk[rg * RPG + r];
                qr = sq[rg * RPG + r];
            }
            s[r] = fmaf(g, s[r], kr * delta);
            o = fmaf(s[r], qr, o);
        }
        red_o[rg][c] = o;
        STRATA_HIP_LDS_BARRIER();
        if (rg == 0) oc_out[(size_t) t * rs + (size_t) head * S + col] = (red_o[0][c] + red_o[1][c] + red_o[2][c] + red_o[3][c]) * rs_s;
    }
    int wcol = col;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
    asm volatile("" : "+v"(wcol));
#endif
    float* const wbase = state + ((size_t) (rg * RPG) * HV + head) * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) wbase[r * rs + wcol] = s[r];
}
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
// v100/gdn-chunk: 4-accumulator chain-split recurrence (opt-in STRATA_GDN_REC_WARP=2 on Volta sm_70).
__global__ void __launch_bounds__(CB * RG) gdn_rec_cols_pipe_fast_kernel(float* __restrict__ state,
                                                                        const float* __restrict__ h,
                                                                        const float* __restrict__ gate,
                                                                        const float* __restrict__ beta,
                                                                        float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;
    __shared__ __align__(16) float sk[S], sq[S], red[RG][CB];
    if (T <= 0 || !state || !h || !gate || !beta || !oc_out) return;
    const int head = blockIdx.x / NCB, cb = blockIdx.x % NCB;
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head % HK;
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        __syncthreads();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        __syncthreads();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv[r & 3] = fmaf(s[r], sk[rg * RPG + r], kv[r & 3]);
        red[rg][c] = (kv[0] + kv[1]) + (kv[2] + kv[3]);
        __syncthreads();
        const float kv_col = red[0][c] + red[1][c] + red[2][c] + red[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o[r & 3] = fmaf(s[r], sq[rg * RPG + r], o[r & 3]);
        }
        __syncthreads();
        red[rg][c] = (o[0] + o[1]) + (o[2] + o[3]);
        __syncthreads();
        if (rg == 0) oc_out[(size_t) t * rs + (size_t) head * S + col] = (red[0][c] + red[1][c] + red[2][c] + red[3][c]) * rsqrtf((float) S);
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}
#endif
