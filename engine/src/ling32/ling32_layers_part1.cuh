// src/ling32/ling32_layers_part1.cuh - common device helpers (pure Wave32 DPP reductions, WGP-safe LDS barriers) and KDA kernels.
// Supports both CUDA (sm_86+) and HIP (RX 7800 XT gfx1101 Wave32).
// Included inside the anonymous namespace of engine/src/ling32/ling32_layers.cu.
#pragma once

using namespace dev;

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "ling32_layers_part1 requires Wave32 (gfx1101)");
#endif

// WGP-safe lgkmcnt(0)-only LDS barrier for gfx1101 (avoids llvm/llvm-project#220357 hazard without vmcnt stall).
__device__ __forceinline__ void l32_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // gfx11 simm16: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); }

template <int O>
__device__ __forceinline__ int warp_shfl_xor_i32(int v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
        return __builtin_amdgcn_mov_dpp(v, 0x160 | O, 0xF, 0xF, false);
    }
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, O);
#endif
}
template <int O>
__device__ __forceinline__ float warp_shfl_xor_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __int_as_float(warp_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, O);
#endif
}
__device__ __forceinline__ int warp_bcast_i32(int v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __builtin_amdgcn_readlane(v, src_lane);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}
__device__ __forceinline__ float warp_bcast_f32(float v, int src_lane) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src_lane));
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
    v += warp_shfl_xor_f32<16>(v);
    v += warp_shfl_xor_f32<8>(v);
    v += warp_shfl_xor_f32<4>(v);
    v += warp_shfl_xor_f32<2>(v);
    v += warp_shfl_xor_f32<1>(v);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, warp_shfl_xor_f32<16>(v));
    v = fmaxf(v, warp_shfl_xor_f32<8>(v));
    v = fmaxf(v, warp_shfl_xor_f32<4>(v));
    v = fmaxf(v, warp_shfl_xor_f32<2>(v));
    v = fmaxf(v, warp_shfl_xor_f32<1>(v));
    return v;
}
__device__ __forceinline__ void warp_top2_step(float& m1, float& m2, float b1, float b2) {
    const float n1 = fmaxf(m1, b1);
    m2 = fmaxf(fminf(m1, b1), fmaxf(m2, b2));
    m1 = n1;
}
__device__ __forceinline__ void warp_top2(float& m1, float& m2) {
    warp_top2_step(m1, m2, warp_shfl_xor_f32<16>(m1), warp_shfl_xor_f32<16>(m2));
    warp_top2_step(m1, m2, warp_shfl_xor_f32<8>(m1), warp_shfl_xor_f32<8>(m2));
    warp_top2_step(m1, m2, warp_shfl_xor_f32<4>(m1), warp_shfl_xor_f32<4>(m2));
    warp_top2_step(m1, m2, warp_shfl_xor_f32<2>(m1), warp_shfl_xor_f32<2>(m2));
    warp_top2_step(m1, m2, warp_shfl_xor_f32<1>(m1), warp_shfl_xor_f32<1>(m2));
}
__device__ __forceinline__ void warp_argmax_step(float& bv, int& bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
__device__ __forceinline__ void warp_argmax(float& bv, int& bi) {
    warp_argmax_step(bv, bi, warp_shfl_xor_f32<16>(bv), warp_shfl_xor_i32<16>(bi));
    warp_argmax_step(bv, bi, warp_shfl_xor_f32<8>(bv), warp_shfl_xor_i32<8>(bi));
    warp_argmax_step(bv, bi, warp_shfl_xor_f32<4>(bv), warp_shfl_xor_i32<4>(bi));
    warp_argmax_step(bv, bi, warp_shfl_xor_f32<2>(bv), warp_shfl_xor_i32<2>(bi));
    warp_argmax_step(bv, bi, warp_shfl_xor_f32<1>(bv), warp_shfl_xor_i32<1>(bi));
}
// sm: >= 33 floats.  Every thread of the block must call; all get the sum.
__device__ float block_sum(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[w] = v;
    l32_lds_barrier();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : 0.0f;
        r = warp_sum(r);
        if (lane == 0) sm[32] = r;
    }
    l32_lds_barrier();
    return sm[32];
}
__device__ float block_max(float v, float* sm) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_max(v);
    if (lane == 0) sm[w] = v;
    l32_lds_barrier();
    if (w == 0) {
        float r = lane < nw ? sm[lane] : -FLT_MAX;
        r = warp_max(r);
        if (lane == 0) sm[32] = r;
    }
    l32_lds_barrier();
    return sm[32];
}

// ============================================================================================ KDA
// conv(4 taps, the current token on the LAST tap) + SiLU for q, k, v; headwise L2 norm of q and k (x * rsqrt(sum x^2 + 1e-6)), q also * hd^-0.5.
// grid (N, H), block hd.  hist [3][C][3] holds the previous 3 raw projection values (oldest first) of q, k, v.
__global__ void __launch_bounds__(128, 4) kda_prep_kernel(const float* __restrict__ proj, int ps, const float* __restrict__ qw, const float* __restrict__ kw, const float* __restrict__ vw,
                                const float* __restrict__ hist, float* __restrict__ qn, float* __restrict__ kn, float* __restrict__ vc, int H, int hd) {
    const int t = blockIdx.x, h = blockIdx.y, C = H * hd, c = h * hd + threadIdx.x;
    __shared__ float sm[40];
    float y[3];
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = t - 3 + j;
            const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
            acc += w[j] * x;
        }
        y[which] = siluf(acc);
    }
    const float qs = block_sum(y[0] * y[0], sm), ks = block_sum(y[1] * y[1], sm);
    const size_t o = static_cast<size_t>(t) * C + c;
    qn[o] = y[0] * (1.0f / sqrtf(qs + 1e-6f)) * rsqrtf(static_cast<float>(hd));
    kn[o] = y[1] * (1.0f / sqrtf(ks + 1e-6f));
    vc[o] = y[2];
}

// new history = the last 3 raw values of the sequence [old hist, batch]; each thread owns its own (which, channel) entries
__global__ void __launch_bounds__(128, 4) kda_hist_kernel(const float* __restrict__ proj, int ps, float* __restrict__ hist, int N, int C, float* __restrict__ ext, int ext_len) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, which = blockIdx.y;
    if (c >= C) return;
    float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
    const float old[3] = {hp[0], hp[1], hp[2]};
    if (ext) {   // speculative verify: the raw sequence [old history, the N rows], so that any accepted prefix can rebuild its history
        float* e = ext + (static_cast<size_t>(which) * C + c) * ext_len;
        e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
        for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
    }
    float nw[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = N - 3 + j;  // raw index in the batch, or negative: into the old history
        nw[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
    }
    hp[0] = nw[0]; hp[1] = nw[1]; hp[2] = nw[2];
}

// the recurrence: per head, thread v owns column v of S[h][d][v] in registers for the whole batch.
//   S *= exp(g)[d];  pred = k^T S;  S += k (beta (v - pred))^T;  o = q^T S;  y = RMSNorm(o) * o_norm * sigmoid(g_proj)
// The sequential KDA step with the causal conv / SiLU / L2 norm of kda_prep and the conv-history update folded in (one launch instead of three; the arithmetic is the same).
template <int HD>
__global__ void __launch_bounds__(HD) kda_step_fused_kernel(float* __restrict__ S, const float* __restrict__ proj, int ps, const float* __restrict__ qw, const float* __restrict__ kw,
                                                            const float* __restrict__ vw, float* __restrict__ hist, const float* __restrict__ beta_raw, const float* __restrict__ A_log,
                                                            const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound, float eps, float* __restrict__ out, int N, int H,
                                                            float* __restrict__ snap, float* __restrict__ ext, int ext_len, const float* __restrict__ bw, const float* __restrict__ hv, int Dm) {
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD, c = h * HD + v;
    __shared__ float sk[HD], sq[HD], sg[HD];
    __shared__ float sm[40];
    __shared__ float sbeta;
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int t = 0; t < N; ++t) {
        if (bw && v < 32) {   // this head's beta logit of token t = row h of b_proj . h_t, in the arithmetic of gemv_f32_kernel (warp 0: float4 per lane, ascending, butterfly); the barriers of block_sum below order it
            const float4* wr = reinterpret_cast<const float4*>(bw + static_cast<size_t>(h) * Dm);
            const float4* xr = reinterpret_cast<const float4*>(hv + static_cast<size_t>(t) * Dm);
            float acc = 0.0f;
            for (int i = v; i < (Dm >> 2); i += 32) {
                const float4 w = wr[i];
                const float4 xv = xr[i];
                acc += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
            }
            acc = warp_sum(acc);
            if (v == 0) sbeta = acc;
        }
        float y[3];
#pragma unroll
        for (int which = 0; which < 3; ++which) {
            const float* w = (which == 0 ? qw : which == 1 ? kw : vw) + static_cast<size_t>(c) * 4;
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = t - 3 + j;
                const float x = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : hist[(static_cast<size_t>(which) * C + c) * 3 + (3 + idx)];
                acc += w[j] * x;
            }
            y[which] = siluf(acc);
        }
        const float qs = block_sum(y[0] * y[0], sm), ks = block_sum(y[1] * y[1], sm);
        sq[v] = y[0] * (1.0f / sqrtf(qs + 1e-6f)) * rsqrtf(static_cast<float>(HD));
        sk[v] = y[1] * (1.0f / sqrtf(ks + 1e-6f));
        sg[v] = expf(lower_bound * sigmoidf(a_exp * (proj[static_cast<size_t>(t) * ps + 3 * C + c] + dt_bias[c])));
        l32_lds_barrier();
        const float beta = sigmoidf(bw ? sbeta : beta_raw[static_cast<size_t>(t) * H + h]);
        const float vt = y[2];
        float pred = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] *= sg[d];
            pred += sk[d] * s[d];
        }
        const float delta = beta * (vt - pred);
        float o = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] += sk[d] * delta;
            o += sq[d] * s[d];
        }
        if (snap && t < N - 1) {   // speculative verify: S after token t
            float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
        }
        const float ss = block_sum(o * o, sm);
        const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
        out[static_cast<size_t>(t) * C + c] = o * r * o_norm[v] * sigmoidf(proj[static_cast<size_t>(t) * ps + 4 * C + c]);
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
    // conv history: the last 3 raw projections of this channel (only this thread reads and writes them)
#pragma unroll
    for (int which = 0; which < 3; ++which) {
        float* hp = hist + (static_cast<size_t>(which) * C + c) * 3;
        const float old[3] = {hp[0], hp[1], hp[2]};
        if (ext) {   // speculative verify: the raw sequence [old history, the N rows] (any accepted prefix rebuilds its history from it)
            float* e = ext + (static_cast<size_t>(which) * C + c) * ext_len;
            e[0] = old[0]; e[1] = old[1]; e[2] = old[2];
            for (int i = 0; i < N; ++i) e[3 + i] = proj[static_cast<size_t>(i) * ps + which * C + c];
        }
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int idx = N - 3 + j;
            hp[j] = idx >= 0 ? proj[static_cast<size_t>(idx) * ps + which * C + c] : old[3 + idx];
        }
    }
}

template <int HD>
__global__ void __launch_bounds__(HD) kda_step_kernel(float* __restrict__ S, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vc,
                                                      const float* __restrict__ f_raw, int fs, const float* __restrict__ g_raw, int gs, const float* __restrict__ beta_raw,
                                                      const float* __restrict__ A_log, const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound,
                                                      float eps, float* __restrict__ out, int N, int H, float* __restrict__ snap) {
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD;
    __shared__ float sk[HD], sq[HD], sg[HD];
    __shared__ float sm[40];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int t = 0; t < N; ++t) {
        sk[v] = kn[static_cast<size_t>(t) * C + h * HD + v];
        sq[v] = qn[static_cast<size_t>(t) * C + h * HD + v];
        sg[v] = expf(lower_bound * sigmoidf(a_exp * (f_raw[static_cast<size_t>(t) * fs + h * HD + v] + dt_bias[h * HD + v])));
        l32_lds_barrier();
        const float beta = sigmoidf(beta_raw[static_cast<size_t>(t) * H + h]);
        const float vt = vc[static_cast<size_t>(t) * C + h * HD + v];
        float pred = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] *= sg[d];
            pred += sk[d] * s[d];
        }
        const float delta = beta * (vt - pred);
        float o = 0.0f;
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            s[d] += sk[d] * delta;
            o += sq[d] * s[d];
        }
        if (snap && t < N - 1) {   // speculative verify: S after token t (a rejected tail restores from here)
            float* sp = snap + static_cast<size_t>(t) * H * HD * HD + static_cast<size_t>(h) * HD * HD;
#pragma unroll
            for (int d = 0; d < HD; ++d) sp[static_cast<size_t>(d) * HD + v] = s[d];
        }
        const float ss = block_sum(o * o, sm);
        const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
        out[static_cast<size_t>(t) * C + h * HD + v] = o * r * o_norm[v] * sigmoidf(g_raw[static_cast<size_t>(t) * gs + h * HD + v]);
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}


// The chunk-parallel (UT / WY) form of the same recurrence, float32, chunks of CH tokens: inside a chunk with G = cumsum(g) (every exponent below is <= 0)
//   A[t][i]  = sum_d k[t][d] k[i][d] e^(G[t][d] - G[i][d])           (i < t)       Aq[t][i] = the same with q[t] (i <= t)
//   U[t]     = beta[t] (v[t] - (k[t] e^G[t])^T S0 - sum_{i<t} A[t][i] U[i])
//   o[t]     = (q[t] e^G[t])^T S0 + sum_{i<=t} Aq[t][i] U[i]
//   S'       = e^G[last] S0 + sum_i (k[i] e^(G[last] - G[i])) U[i]^T
// The sequential recurrence of the kernel above accumulates fp32 rounding over thousands of tokens (each step feeds its error back through k^T S); this form rounds once
// per chunk, and the result tracks an exact (float64) recurrence far better on long prompts.  Same thread layout: thread v owns column v of S.
template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_kernel(float* __restrict__ S, const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vc,
                                                       const float* __restrict__ f_raw, int fs, const float* __restrict__ g_raw, int gs, const float* __restrict__ beta_raw,
                                                       const float* __restrict__ A_log, const float* __restrict__ dt_bias, const float* __restrict__ o_norm, float lower_bound,
                                                       float eps, float* __restrict__ out, int N, int H) {
    constexpr int LD = HD + 1;  // row stride: odd, so a column of the [CH][HD] tiles hits distinct banks
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD;
    extern __shared__ float dyn[];
    float* k_s = dyn;
    float* q_s = k_s + CH * LD;
    float* G_s = q_s + CH * LD;
    float* kE_s = G_s + CH * LD;
    float* qE_s = kE_s + CH * LD;
    float* A_s = qE_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    __shared__ float red[40];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    const float a_exp = expf(A_log[h]);
    for (int s0 = 0; s0 < N; s0 += CH) {
        const int c = min(CH, N - s0);
        float run = 0.0f, vt[CH];
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            vt[t] = 0.0f;
            if (t < c) {
                const size_t tok = static_cast<size_t>(s0 + t);
                k_s[t * LD + v] = kn[tok * C + h * HD + v];
                q_s[t * LD + v] = qn[tok * C + h * HD + v];
                run += lower_bound * sigmoidf(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
                G_s[t * LD + v] = run;
                vt[t] = vc[tok * C + h * HD + v];
            }
        }
        if (v < c) b_s[v] = sigmoidf(beta_raw[static_cast<size_t>(s0 + v) * H + h]);
        l32_lds_barrier();
        for (int p = v; p < c * c; p += HD) {
            const int t = p / c, i = p % c;
            if (i > t) continue;
            float a = 0.0f, aq = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float kk = k_s[i * LD + d] * expf(G_s[t * LD + d] - G_s[i * LD + d]);
                a += k_s[t * LD + d] * kk;
                aq += q_s[t * LD + d] * kk;
            }
            A_s[t * CH + i] = (i < t) ? a : 0.0f;
            Aq_s[t * CH + i] = aq;
        }
        l32_lds_barrier();
        {
            const float Gl = G_s[(c - 1) * LD + v];
            eGl[v] = expf(Gl);
            for (int t = 0; t < c; ++t) {
                const float e = expf(G_s[t * LD + v]), kv = k_s[t * LD + v];
                kE_s[t * LD + v] = kv * e;
                qE_s[t * LD + v] = q_s[t * LD + v] * e;
                k_s[t * LD + v] = kv * expf(Gl - G_s[t * LD + v]);  // k e^(G_last - G_i), for the state update
            }
        }
        l32_lds_barrier();
        float U[CH];
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            U[t] = 0.0f;
            if (t < c) {
                float acc = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; ++d) acc += kE_s[t * LD + d] * s[d];
                float sub = 0.0f;
#pragma unroll
                for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                const float bt = b_s[t];
                U[t] = bt * (vt[t] - acc) - bt * sub;
            }
        }
#pragma unroll
        for (int t = 0; t < CH; ++t) {
            if (t < c) {  // uniform over the block
                float o = 0.0f;
#pragma unroll
                for (int d = 0; d < HD; ++d) o += qE_s[t * LD + d] * s[d];
#pragma unroll
                for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                const float ss = block_sum(o * o, red);
                const float r = 1.0f / sqrtf(ss / static_cast<float>(HD) + eps);
                const size_t tok = static_cast<size_t>(s0 + t);
                out[tok * C + h * HD + v] = o * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
            }
        }
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            float acc = eGl[d] * s[d];
#pragma unroll
            for (int i = 0; i < CH; ++i)
                if (i < c) acc += k_s[i * LD + d] * U[i];
            s[d] = acc;
        }
        if (s0 + CH < N) l32_lds_barrier();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}

// ------------------------------------------------------------------------------------------------ chunk-parallel KDA in two kernels (same arithmetic as kda_chunk_kernel)
// Everything of a chunk that does not depend on the state S (the cumulative gate, the A / Aq matrices, the k e^G, q e^G and k e^(Gl - G) tiles, beta, e^Gl) is computed by one block per
// (head, chunk) and stored in a scratch buffer: 32 heads x (N / CH) blocks instead of 32 blocks.  The second kernel walks the chunks of a head in order: U, the outputs (the 32 row norms
// reduced together instead of one by one: the same warp_sum / cross-warp sum per row), and the state update.
template <int HD, int CH>
constexpr size_t kda_chunk_scr_floats() { return 3ull * CH * HD + 2ull * CH * CH + CH + HD; }

template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_pre_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ f_raw, int fs, const float* __restrict__ beta_raw,
                                                           const float* __restrict__ A_log, const float* __restrict__ dt_bias, float lower_bound, int N, int H, float* __restrict__ scr) {
    constexpr int LD = HD + 1;
    const int h = blockIdx.x, ci = blockIdx.y, v = threadIdx.x, C = H * HD;
    const int s0 = ci * CH, c = min(CH, N - s0);
    extern __shared__ float dyn[];
    float* k_s = dyn;
    float* q_s = k_s + CH * LD;
    float* G_s = q_s + CH * LD;
    float* kE_s = G_s + CH * LD;
    float* qE_s = kE_s + CH * LD;
    float* A_s = qE_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    const float a_exp = expf(A_log[h]);
    float run = 0.0f;
#pragma unroll
    for (int t = 0; t < CH; ++t) {
        if (t < c) {
            const size_t tok = static_cast<size_t>(s0 + t);
            k_s[t * LD + v] = kn[tok * C + h * HD + v];
            q_s[t * LD + v] = qn[tok * C + h * HD + v];
            run += lower_bound * sigmoidf(a_exp * (f_raw[tok * fs + h * HD + v] + dt_bias[h * HD + v]));
            G_s[t * LD + v] = run;
        }
    }
    if (v < c) b_s[v] = sigmoidf(beta_raw[static_cast<size_t>(s0 + v) * H + h]);
    l32_lds_barrier();
    for (int p = v; p < c * c; p += HD) {
        const int t = p / c, i = p % c;
        if (i > t) continue;
        float a = 0.0f, aq = 0.0f;
        for (int d = 0; d < HD; ++d) {
            const float kk = k_s[i * LD + d] * expf(G_s[t * LD + d] - G_s[i * LD + d]);
            a += k_s[t * LD + d] * kk;
            aq += q_s[t * LD + d] * kk;
        }
        A_s[t * CH + i] = (i < t) ? a : 0.0f;
        Aq_s[t * CH + i] = aq;
    }
    l32_lds_barrier();
    {
        const float Gl = G_s[(c - 1) * LD + v];
        eGl[v] = expf(Gl);
        for (int t = 0; t < c; ++t) {
            const float e = expf(G_s[t * LD + v]), kv = k_s[t * LD + v];
            kE_s[t * LD + v] = kv * e;
            qE_s[t * LD + v] = q_s[t * LD + v] * e;
            k_s[t * LD + v] = kv * expf(Gl - G_s[t * LD + v]);
        }
    }
    l32_lds_barrier();
    float* dst = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
    for (int t = 0; t < c; ++t) {
        dst[t * HD + v] = kE_s[t * LD + v];
        dst[CH * HD + t * HD + v] = qE_s[t * LD + v];
        dst[2 * CH * HD + t * HD + v] = k_s[t * LD + v];
    }
    float* dA = dst + 3 * CH * HD;
    for (int p = v; p < c * CH; p += HD) {   // rows t < c of A and Aq (columns i <= t are the written ones)
        dA[p] = A_s[p];
        dA[CH * CH + p] = Aq_s[p];
    }
    float* dB = dA + 2 * CH * CH;
    if (v < c) dB[v] = b_s[v];
    dB[CH + v] = eGl[v];
}

template <int HD, int CH>
__global__ void __launch_bounds__(HD) kda_chunk_seq_kernel(float* __restrict__ S, const float* __restrict__ vc, const float* __restrict__ g_raw, int gs, const float* __restrict__ o_norm, float eps,
                                                           float* __restrict__ out, int N, int H, const float* __restrict__ scr) {
    constexpr int LD = HD + 1, NW = HD / 32;
    const int h = blockIdx.x, v = threadIdx.x, C = H * HD, w = v >> 5, lane = v & 31;
    extern __shared__ float dyn[];
    float* kE_s = dyn;
    float* qE_s = kE_s + CH * LD;
    float* k_s = qE_s + CH * LD;
    float* vc_s = k_s + CH * LD;
    float* A_s = vc_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    __shared__ float parts[CH * NW], ssv[CH];
    float s[HD];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int d = 0; d < HD; ++d) s[d] = Sh[static_cast<size_t>(d) * HD + v];
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        const float* src = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                kE_s[t * LD + v] = src[t * HD + v];
                qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                vc_s[t * LD + v] = vc[static_cast<size_t>(s0 + t) * C + h * HD + v];
            }
        const float* sA = src + 3 * CH * HD;
        for (int p = v; p < c * CH; p += HD) {
            A_s[p] = sA[p];
            Aq_s[p] = sA[CH * CH + p];
        }
        const float* sB = sA + 2 * CH * CH;
        if (v < c) b_s[v] = sB[v];
        eGl[v] = sB[CH + v];
        l32_lds_barrier();
        // U: the products k e^G . S of all rows are independent chains (each in the order d = 0 .. HD - 1): interleaved, then the short recurrence over the rows
        float U[CH];
        {
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) accd[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) accd[t] += kE_s[t * LD + d] * sd;   // rows t >= c hold stale tiles: their results are never used
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                U[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                    const float bt = b_s[t];
                    U[t] = bt * (vc_s[t * LD + v] - accd[t]) - bt * sub;
                }
            }
        }
        float O[CH];
        {
#pragma unroll
            for (int t = 0; t < CH; ++t) O[t] = 0.0f;
#pragma unroll
            for (int d = 0; d < HD; ++d) {
                const float sd = s[d];
#pragma unroll
                for (int t = 0; t < CH; ++t) O[t] += qE_s[t * LD + d] * sd;
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                if (t < c) {
                    float o = O[t];
#pragma unroll
                    for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                    O[t] = o;
                    const float wsum = warp_sum(o * o);
                    if (lane == 0) parts[t * NW + w] = wsum;
                }
            }
        }
        l32_lds_barrier();
        for (int t = w; t < c; t += NW) {   // the cross-warp sum of block_sum, per row
            float r = lane < NW ? parts[t * NW + lane] : 0.0f;
            r = warp_sum(r);
            if (lane == 0) ssv[t] = r;
        }
        l32_lds_barrier();
#pragma unroll
        for (int t = 0; t < CH; ++t)
            if (t < c) {
                const float r = 1.0f / sqrtf(ssv[t] / static_cast<float>(HD) + eps);
                const size_t tok = static_cast<size_t>(s0 + t);
                out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
            }
#pragma unroll
        for (int d = 0; d < HD; ++d) {
            float acc = eGl[d] * s[d];
#pragma unroll
            for (int i = 0; i < CH; ++i)
                if (i < c) acc += k_s[i * LD + d] * U[i];
            s[d] = acc;
        }
        if (s0 + CH < N) l32_lds_barrier();
    }
#pragma unroll
    for (int d = 0; d < HD; ++d) Sh[static_cast<size_t>(d) * HD + v] = s[d];
}

// The same chunk walk with TWO threads per state column (256 threads per head): thread (v, hf) keeps the state rows d in [hf * HD / 2, (hf + 1) * HD / 2) of column v, i.e. 64 registers instead of 128.
// kda_chunk_seq_kernel needs more than the 256 VGPRs a wave can have on AMD and spills 3.3 KB per lane: the shared-memory tile reads (kE_s[t][d] for 8 rows and 128 columns, one dword at a time)
// were merged in pairs by the load optimizer, each pair with its own base address, and those address registers were hoisted out of the chunk loop.  Here the tiles have a row stride of 132
// floats and every read is one float4 (ds_load_b128, immediate offset), 4 consecutive columns d of one row.
// The arithmetic and its ORDER are unchanged: every sum over d keeps the order d = 0 .. HD - 1 (the first half accumulates d < HD / 2 from 0 and hands its partial sums to the second half through
// shared memory, which continues them), and the U recurrence, the norms and the state update are the same expressions.  The second half owns the row results (U, O) and writes the output; the
// state update runs on both halves.
template <int HD, int CH>
__global__ void __launch_bounds__(2 * HD) kda_chunk_seq2_kernel(float* __restrict__ S, const float* __restrict__ vc, const float* __restrict__ g_raw, int gs, const float* __restrict__ o_norm, float eps,
                                                                float* __restrict__ out, int N, int H, const float* __restrict__ scr) {
    static_assert(CH % 4 == 0 && HD % 8 == 0, "float4 tiles");
    // The two spots where a product pair meets a sum are written with explicit operations, so that the result does not depend on the compiler's contraction choice (two toolchains,
    // AMD clang 23 and 24, fused them differently and moved the long_4k golden KL from 1e-5 to 3e-4): U = fma(bt, x, -(bt sub)), and the first term of the state update fma(k0, U0, e s).
    // These are the choices that reproduce kda_chunk_seq_kernel bit for bit on both toolchains (nine variants were compared, fm3 of them).
    constexpr int LD = HD + 4, NW = HD / 32, HH = HD / 2;
    const int tid = threadIdx.x, v = tid & (HD - 1), hf = tid / HD, h = blockIdx.x, C = H * HD, w = v >> 5, lane = v & 31, wid = tid >> 5;
    extern __shared__ __align__(16) float dyn[];
    float* kE_s = dyn;
    float* qE_s = kE_s + CH * LD;
    float* k_s = qE_s + CH * LD;
    float* vc_s = k_s + CH * LD;
    float* A_s = vc_s + CH * LD;
    float* Aq_s = A_s + CH * CH;
    float* b_s = Aq_s + CH * CH;
    float* eGl = b_s + CH;
    float* pacc = eGl + HD;     // [CH][HD] partial sums k e^G . S over d < HD / 2
    float* pO = pacc + CH * HD;   // [CH][HD] partial sums q e^G . S
    float* Ush = pO + CH * HD;    // [CH][HD] U of the chunk rows, for the state update of both halves
    __shared__ float parts[CH * NW], ssv[CH];
    float s[HH];
    float* Sh = S + static_cast<size_t>(h) * HD * HD;
#pragma unroll
    for (int j = 0; j < HH; ++j) s[j] = Sh[static_cast<size_t>(hf * HH + j) * HD + v];
    for (int ci = 0, s0 = 0; s0 < N; ++ci, s0 += CH) {
        const int c = min(CH, N - s0);
        const float* src = scr + (static_cast<size_t>(ci) * H + h) * kda_chunk_scr_floats<HD, CH>();
        if (hf == 0) {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    kE_s[t * LD + v] = src[t * HD + v];
                    qE_s[t * LD + v] = src[CH * HD + t * HD + v];
                }
        } else {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    k_s[t * LD + v] = src[2 * CH * HD + t * HD + v];
                    vc_s[t * LD + v] = vc[static_cast<size_t>(s0 + t) * C + h * HD + v];
                }
            const float* sA = src + 3 * CH * HD;
            for (int p = v; p < c * CH; p += HD) {
                A_s[p] = sA[p];
                Aq_s[p] = sA[CH * CH + p];
            }
            const float* sB = sA + 2 * CH * CH;
            if (v < c) b_s[v] = sB[v];
            eGl[v] = sB[CH + v];
        }
        l32_lds_barrier();
        float O[CH];
        float U[CH];
        if (hf == 0) {   // d = 0 .. HD / 2 - 1, from zero
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) { accd[t] = 0.0f; O[t] = 0.0f; }
#pragma unroll
            for (int tg = 0; tg < CH; tg += 2) {   // two rows at a time: fewer live tile registers (the chains of different rows are independent, so the order of every sum is unchanged)
#pragma unroll
                for (int d = 0; d < HH; d += 4) {
                    // the tile address of this step depends (through an empty asm) on the accumulators of the previous step: the reads cannot be hoisted ahead of it, which the scheduler
                    // otherwise does for the whole unrolled loop and spills
                    int dd = d;
                    L32_DEP_BARRIER(dd, accd[tg], accd[tg + 1], O[tg], O[tg + 1]);
#pragma unroll
                    for (int t = tg; t < tg + 2; ++t) {
                        const float4 ke = *reinterpret_cast<const float4*>(&kE_s[t * LD + dd]);
                        const float4 qe = *reinterpret_cast<const float4*>(&qE_s[t * LD + dd]);
                        accd[t] += ke.x * s[d];
                        accd[t] += ke.y * s[d + 1];
                        accd[t] += ke.z * s[d + 2];
                        accd[t] += ke.w * s[d + 3];
                        O[t] += qe.x * s[d];
                        O[t] += qe.y * s[d + 1];
                        O[t] += qe.z * s[d + 2];
                        O[t] += qe.w * s[d + 3];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) { pacc[t * HD + v] = accd[t]; pO[t * HD + v] = O[t]; }
        }
        l32_lds_barrier();
        if (hf == 1) {   // d = HD / 2 .. HD - 1, continuing the partial sums
            float accd[CH];
#pragma unroll
            for (int t = 0; t < CH; ++t) { accd[t] = pacc[t * HD + v]; O[t] = pO[t * HD + v]; }
#pragma unroll
            for (int tg = 0; tg < CH; tg += 2) {   // two rows at a time: fewer live tile registers (the chains of different rows are independent, so the order of every sum is unchanged)
#pragma unroll
                for (int d = 0; d < HH; d += 4) {
                    // the tile address of this step depends (through an empty asm) on the accumulators of the previous step: the reads cannot be hoisted ahead of it, which the scheduler
                    // otherwise does for the whole unrolled loop and spills
                    int dd = d;
                    L32_DEP_BARRIER(dd, accd[tg], accd[tg + 1], O[tg], O[tg + 1]);
#pragma unroll
                    for (int t = tg; t < tg + 2; ++t) {
                        const float4 ke = *reinterpret_cast<const float4*>(&kE_s[t * LD + HH + dd]);
                        const float4 qe = *reinterpret_cast<const float4*>(&qE_s[t * LD + HH + dd]);
                        accd[t] += ke.x * s[d];
                        accd[t] += ke.y * s[d + 1];
                        accd[t] += ke.z * s[d + 2];
                        accd[t] += ke.w * s[d + 3];
                        O[t] += qe.x * s[d];
                        O[t] += qe.y * s[d + 1];
                        O[t] += qe.z * s[d + 2];
                        O[t] += qe.w * s[d + 3];
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                U[t] = 0.0f;
                if (t < c) {
                    float sub = 0.0f;
#pragma unroll
                    for (int i = 0; i < t; ++i) sub += A_s[t * CH + i] * U[i];
                    const float bt = b_s[t];
                    const float xx = vc_s[t * LD + v] - accd[t];
                    U[t] = __fmaf_rn(bt, xx, -__fmul_rn(bt, sub));
                }
                Ush[t * HD + v] = U[t];
            }
#pragma unroll
            for (int t = 0; t < CH; ++t) {
                if (t < c) {
                    float o = O[t];
#pragma unroll
                    for (int i = 0; i <= t; ++i) o += Aq_s[t * CH + i] * U[i];
                    O[t] = o;
                    const float wsum = warp_sum(o * o);
                    if (lane == 0) parts[t * NW + w] = wsum;
                }
            }
        }
        l32_lds_barrier();
        for (int t = wid; t < c; t += 2 * NW) {   // the cross-warp sum of block_sum, per row
            float r = lane < NW ? parts[t * NW + lane] : 0.0f;
            r = warp_sum(r);
            if (lane == 0) ssv[t] = r;
        }
        l32_lds_barrier();
        if (hf == 1) {
#pragma unroll
            for (int t = 0; t < CH; ++t)
                if (t < c) {
                    const float r = 1.0f / sqrtf(ssv[t] / static_cast<float>(HD) + eps);
                    const size_t tok = static_cast<size_t>(s0 + t);
                    out[tok * C + h * HD + v] = O[t] * r * o_norm[v] * sigmoidf(g_raw[tok * gs + h * HD + v]);
                }
        }
        {   // the state update of this half's rows
            float Uv[CH];
#pragma unroll
            for (int i = 0; i < CH; ++i) Uv[i] = Ush[i * HD + v];
#pragma unroll
            for (int j = 0; j < HH; j += 4) {
                const int d0 = hf * HH + j;
                const float4 eg = *reinterpret_cast<const float4*>(&eGl[d0]);
                float a0, a1, a2, a3;
                {   // the first term of the sum (row 0 of the chunk; c >= 1 always): e s and k0 U0 meet
                    const float4 k0 = *reinterpret_cast<const float4*>(&k_s[d0]);
                    const float u0 = Uv[0];
                    a0 = __fmaf_rn(k0.x, u0, __fmul_rn(eg.x, s[j])); a1 = __fmaf_rn(k0.y, u0, __fmul_rn(eg.y, s[j + 1]));
                    a2 = __fmaf_rn(k0.z, u0, __fmul_rn(eg.z, s[j + 2])); a3 = __fmaf_rn(k0.w, u0, __fmul_rn(eg.w, s[j + 3]));
                }
#pragma unroll
                for (int i = 1; i < CH; ++i)
                    if (i < c) {
                        const float4 kk = *reinterpret_cast<const float4*>(&k_s[i * LD + d0]);
                        a0 = __fmaf_rn(kk.x, Uv[i], a0);
                        a1 = __fmaf_rn(kk.y, Uv[i], a1);
                        a2 = __fmaf_rn(kk.z, Uv[i], a2);
                        a3 = __fmaf_rn(kk.w, Uv[i], a3);
                    }
                s[j] = a0; s[j + 1] = a1; s[j + 2] = a2; s[j + 3] = a3;
                asm volatile("" ::: "memory");
            }
        }
        if (s0 + CH < N) l32_lds_barrier();
    }
#pragma unroll
    for (int j = 0; j < HH; ++j) Sh[static_cast<size_t>(hf * HH + j) * HD + v] = s[j];
}

