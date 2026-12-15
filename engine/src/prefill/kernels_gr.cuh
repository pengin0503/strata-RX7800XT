// Split module from engine/src/prefill/kernels.cu: hyper-connection (GR) kernels.
// gfx1101 (60 CUs, Wave32, 64 MiB MALL) roofline overhaul: pure-LDS STRATA_HIP_LDS_BARRIER(),
// vectorized float4/uint2 loads & stores, and nontemporal streaming weight loads (Delta-KLD = 0.0).
#pragma once

constexpr int GRW_PER = (N + 255) / 256;
constexpr int GRW_PER4 = ((N / 4) + 255) / 256;

__device__ __forceinline__ float gr_div_hc(float v) {
#if defined(__HIPCC__)
    if constexpr ((HC & (HC - 1)) == 0) return v * (1.0f / (float) HC);
#endif
    return v / (float) HC;
}

// ---------------------------------------------------------------- hyper-connection
__global__ void __launch_bounds__(256) gr_norm_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                               float* __restrict__ xn, uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
                               int f16img) {
#if defined(__HIPCC__)
    __shared__ __align__(16) float sh[8];   // 256 threads = 8 x Wave32 on gfx1101
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float rv[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = r[d];
        rv[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float v = rv[k] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
#else
    __shared__ __align__(16) float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        xn[row * N + d] = v;
        const uint16_t h = act16(v);
        xn16[row * N + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[row * N + d] = bf_lo(v, h);
    }
#endif
}
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void __launch_bounds__(256) gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
#if defined(__HIPCC__)
    __shared__ __align__(16) float sh[8];   // 256 threads = 8 x Wave32 on gfx1101
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float rv[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = r[d];
        rv[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float v = rv[k] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
#else
    __shared__ __align__(16) float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
#endif
}
__global__ void __launch_bounds__(256) gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float x = R[j] * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s = gr_div_hc(s);
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
// Vectorized float4/uint2 HC mix+epilogue (bit-exact vs gr_mix_r_kernel: identical per-element FMA order).
template <bool NtW = false>
__global__ void __launch_bounds__(256, 4) gr_mix_r_vec4_kernel(
    const float4* __restrict__ R4, const float* __restrict__ rs, const float4* __restrict__ w4,
    const float4* __restrict__ g4, float4* __restrict__ mixed4, uint2* __restrict__ mixed16_4,
    int64_t T, uint2* __restrict__ mixed_h_4, uint2* __restrict__ mixed16_lo_4) {
    constexpr int64_t N4 = N >> 2;
    constexpr int64_t D4 = D >> 2;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= T * N4) return;
    const int64_t t = i4 / N4, d4 = i4 - t * N4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j4 = t * D4 + (int64_t) c * N4 + d4;
        const float4 rv = R4[j4];
        const float4 gv = pf_nt_load_f4<NtW>(g4 + j4);
        const float4 wv = pf_nt_load_f4<NtW>(w4 + (int64_t) c * N4 + d4);
        const float rsc = rs[t * HC + c];
        s0 = fmaf(rv.x * rsc * wv.x, sigm(gv.x), s0);
        s1 = fmaf(rv.y * rsc * wv.y, sigm(gv.y), s1);
        s2 = fmaf(rv.z * rsc * wv.z, sigm(gv.z), s2);
        s3 = fmaf(rv.w * rsc * wv.w, sigm(gv.w), s3);
    }
    s0 = gr_div_hc(s0);
    s1 = gr_div_hc(s1);
    s2 = gr_div_hc(s2);
    s3 = gr_div_hc(s3);
    mixed4[i4] = make_float4(s0, s1, s2, s3);
    if (mixed16_4) {
        const uint16_t h0 = act16(s0), h1 = act16(s1), h2 = act16(s2), h3 = act16(s3);
        mixed16_4[i4] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        if (mixed16_lo_4) {
            const uint16_t l0 = bf_lo(s0, h0), l1 = bf_lo(s1, h1), l2 = bf_lo(s2, h2), l3 = bf_lo(s3, h3);
            mixed16_lo_4[i4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
        }
    }
    if (mixed_h_4) {
        const uint16_t f0 = hf(s0), f1 = hf(s1), f2 = hf(s2), f3 = hf(s3);
        mixed_h_4[i4] = make_uint2((uint32_t) f0 | ((uint32_t) f1 << 16), (uint32_t) f2 | ((uint32_t) f3 << 16));
    }
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
template <bool NtW = false>
__global__ void __launch_bounds__(256) gr_write_norm_rs_kernel(float* __restrict__ R, const float* __restrict__ bo,
                                                               const float* __restrict__ inj, int64_t inj_ld,
                                                               const float* __restrict__ w, float eps,
                                                               float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                                               uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
#if defined(__HIPCC__)
    __shared__ __align__(16) float sh[8];
#else
    __shared__ __align__(16) float sh[32];
#endif
    __shared__ __align__(16) float xs[N];   // the vector path's row, read back in the scalar thread order
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c]));
    if constexpr ((N & 3) == 0) {
        if ((((uintptr_t) r | (uintptr_t) (bo + t * N) | (uintptr_t) (w + c * N)) & 15u) == 0 &&
            (((uintptr_t) (xn16 + xo)) & 7u) == 0 && (xn16_lo == nullptr || (((uintptr_t) (xn16_lo + xo)) & 7u) == 0)) {
            constexpr int N4 = N / 4;
            float4* r4 = reinterpret_cast<float4*>(r);
            const float4* bo4 = reinterpret_cast<const float4*>(bo + t * N);
            const float4* w4 = reinterpret_cast<const float4*>(w + c * N);
            uint2* x4 = reinterpret_cast<uint2*>(xn16 + xo);
            uint2* xlo4 = xn16_lo ? reinterpret_cast<uint2*>(xn16_lo + xo) : nullptr;
            // #6776: the vector loads and stores stay, but the sum of squares must keep the scalar path's order
            // (thread t adds x*x over d = t + 256 k, k ascending), or rs differs in the last bit and the BF16 rows
            // flip near-ties.  The written row goes through shared memory so each thread can read its own
            // d = t + 256 k elements; x*x + ss is the same expression as gr_norm_rs_kernel's loop.
            float4 v[GRW_PER4];
            int k = 0;
#pragma unroll
            for (int d4 = threadIdx.x; d4 < N4; d4 += 256, ++k) {
                const float4 rv = r4[d4];
                const float4 bv = bo4[d4];
                const float4 xv = make_float4(fmaf(bv.x, sc, rv.x), fmaf(bv.y, sc, rv.y),
                                              fmaf(bv.z, sc, rv.z), fmaf(bv.w, sc, rv.w));
                r4[d4] = xv;
                v[k] = xv;
                reinterpret_cast<float4*>(xs)[d4] = xv;
            }
            STRATA_HIP_LDS_BARRIER();
            float ss = 0.0f;
#pragma unroll
            for (int d = threadIdx.x; d < N; d += 256) ss += xs[d] * xs[d];
            const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
            if (threadIdx.x == 0) rs_out[row] = rs;
            k = 0;
#pragma unroll
            for (int d4 = threadIdx.x; d4 < N4; d4 += 256, ++k) {
                const float4 wv = pf_nt_load_f4<NtW>(w4 + d4);
                const float y0 = v[k].x * rs * wv.x, y1 = v[k].y * rs * wv.y;
                const float y2 = v[k].z * rs * wv.z, y3 = v[k].w * rs * wv.w;
                const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
                const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
                const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
                const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
                const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
                x4[d4] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
                if (xlo4) {
                    const uint16_t l0 = bf_lo(y0, h0), l1 = bf_lo(y1, h1), l2 = bf_lo(y2, h2), l3 = bf_lo(y3, h3);
                    xlo4[d4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
                }
            }
            return;
        }
    }
    float v[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = fmaf(bo[t * N + d], sc, r[d]);
        r[d] = x;
        v[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}
// S23 (opt-in STRATA_CVEC_FUSE=1): a steered layer's FFN write, its control vector and the next half's norm in one
// pass over R (was gr_write + cvec_apply + gr_norm_rs: three).  The write is gr_write_kernel's, the vector
// cvec_kernel's (the same per-thread dot order over d = tid + 256 k, the same two-level xor reduction), the norm
// gr_norm_rs_kernel's (the same ss order and block_sum): the same bits.
__global__ void __launch_bounds__(256) gr_write_cvec_norm_rs_kernel(
    float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ v_l, const float* __restrict__ s_l, const int* __restrict__ on, int mode,
    const float* __restrict__ w, float eps, float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
#if defined(__HIPCC__)
    __shared__ __align__(16) float sh[8];
#else
    __shared__ __align__(16) float sh[32];
    __shared__ __align__(16) float part[8];
#endif
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int64_t t = row / HC;
    const int c = (int) (row % HC);
    float* r = R + row * N;
    const float sc = 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c]));
    const float s = *s_l;
    const bool steer = *on != 0 && s != 0.0f;
    float x[GRW_PER];
    float dot = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float xv = fmaf(bo[t * N + d], sc, r[d]);
        x[k] = xv;
        if (steer && mode == 0) dot = fmaf(xv, v_l[d], dot);
    }
    if (steer && mode == 0) {
#if defined(__HIPCC__)
        dot = block_sum(dot, sh) * s;
#else
        dot = warp_sum(dot);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = dot;
        STRATA_HIP_LDS_BARRIER();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < 8 ? part[threadIdx.x] : 0.0f;
            p = warp_sum(p);
            if (threadIdx.x == 0) part[0] = p;
        }
        STRATA_HIP_LDS_BARRIER();
        dot = part[0] * s;
#endif
    }
    float ss = 0.0f;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        float xv = x[k];
        if (steer) xv = mode == 0 ? fmaf(-dot, v_l[d], xv) : xv + v_l[d];
        r[d] = xv;
        x[k] = xv;
        ss += xv * xv;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float y = x[k] * rs * w[c * N + d];
        const uint16_t h = act16(y);
        xn16[t * ldx + (int64_t) c * N + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[t * ldx + (int64_t) c * N + d] = bf_lo(y, h);
    }
}
__global__ void __launch_bounds__(256) gr_silu_kernel(const float* __restrict__ lo, uint16_t* __restrict__ lo16, uint16_t* __restrict__ lo16_lo,
                               int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = gr_div_hc(lo[i]);
    const float v = x / (1.0f + __expf(-x));
    const uint16_t h = act16(v);
    lo16[i] = h;
    if (lo16_lo) lo16_lo[i] = bf_lo(v, h);
}
__global__ void __launch_bounds__(256, 4) gr_silu_vec4_kernel(const float4* __restrict__ lo4, uint2* __restrict__ lo16_4,
                                                              uint2* __restrict__ lo16_lo_4, int64_t n4) {
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const float4 lv = lo4[i4];
    const float x0 = gr_div_hc(lv.x), x1 = gr_div_hc(lv.y), x2 = gr_div_hc(lv.z), x3 = gr_div_hc(lv.w);
    const float v0 = x0 / (1.0f + __expf(-x0)), v1 = x1 / (1.0f + __expf(-x1));
    const float v2 = x2 / (1.0f + __expf(-x2)), v3 = x3 / (1.0f + __expf(-x3));
    const uint16_t h0 = act16(v0), h1 = act16(v1), h2 = act16(v2), h3 = act16(v3);
    lo16_4[i4] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
    if (lo16_lo_4) {
        const uint16_t l0 = bf_lo(v0, h0), l1 = bf_lo(v1, h1), l2 = bf_lo(v2, h2), l3 = bf_lo(v3, h3);
        lo16_lo_4[i4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
    }
}
__global__ void __launch_bounds__(256) gr_mix_kernel(const float* __restrict__ xn, const float* __restrict__ g, float* __restrict__ mixed,
                              uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
                              uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        s = fmaf(xn[j], sigm(g[j]), s);
    }
    s = gr_div_hc(s);
    mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
template <bool NtStream = false>
__global__ void __launch_bounds__(256, 4) gr_mix_vec4_kernel(
    const float4* __restrict__ xn4, const float4* __restrict__ g4, float4* __restrict__ mixed4,
    uint2* __restrict__ mixed16_4, int64_t T, uint2* __restrict__ mixed_h_4, uint2* __restrict__ mixed16_lo_4) {
    constexpr int64_t N4 = N >> 2;
    constexpr int64_t D4 = D >> 2;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= T * N4) return;
    const int64_t t = i4 / N4, d4 = i4 - t * N4;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j4 = t * D4 + (int64_t) c * N4 + d4;
        const float4 xv = pf_nt_load_f4<NtStream>(xn4 + j4);
        const float4 gv = pf_nt_load_f4<NtStream>(g4 + j4);
        s0 = fmaf(xv.x, sigm(gv.x), s0);
        s1 = fmaf(xv.y, sigm(gv.y), s1);
        s2 = fmaf(xv.z, sigm(gv.z), s2);
        s3 = fmaf(xv.w, sigm(gv.w), s3);
    }
    s0 = gr_div_hc(s0);
    s1 = gr_div_hc(s1);
    s2 = gr_div_hc(s2);
    s3 = gr_div_hc(s3);
    mixed4[i4] = make_float4(s0, s1, s2, s3);
    if (mixed16_4) {
        const uint16_t h0 = act16(s0), h1 = act16(s1), h2 = act16(s2), h3 = act16(s3);
        mixed16_4[i4] = make_uint2((uint32_t) h0 | ((uint32_t) h1 << 16), (uint32_t) h2 | ((uint32_t) h3 << 16));
        if (mixed16_lo_4) {
            const uint16_t l0 = bf_lo(s0, h0), l1 = bf_lo(s1, h1), l2 = bf_lo(s2, h2), l3 = bf_lo(s3, h3);
            mixed16_lo_4[i4] = make_uint2((uint32_t) l0 | ((uint32_t) l1 << 16), (uint32_t) l2 | ((uint32_t) l3 << 16));
        }
    }
    if (mixed_h_4) {
        const uint16_t f0 = hf(s0), f1 = hf(s1), f2 = hf(s2), f3 = hf(s3);
        mixed_h_4[i4] = make_uint2((uint32_t) f0 | ((uint32_t) f1 << 16), (uint32_t) f2 | ((uint32_t) f3 << 16));
    }
}
__global__ void __launch_bounds__(256) gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c])), R[i]);
}
__global__ void __launch_bounds__(256, 4) gr_write_vec4_kernel(float4* __restrict__ R4, const float4* __restrict__ bo4,
                                                               const float* __restrict__ inj, int64_t inj_ld, int64_t T) {
    constexpr int64_t N4 = N >> 2;
    constexpr int64_t D4 = D >> 2;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= T * D4) return;
    const int64_t t = i4 / D4, rem = i4 - t * D4, c = rem / N4, d4 = rem - c * N4;
    const float sc = 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c]));
    const float4 bv = bo4[t * N4 + d4];
    const float4 rv = R4[i4];
    R4[i4] = make_float4(fmaf(bv.x, sc, rv.x), fmaf(bv.y, sc, rv.y), fmaf(bv.z, sc, rv.z), fmaf(bv.w, sc, rv.w));
}
__global__ void __launch_bounds__(256) gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}
__global__ void __launch_bounds__(256, 4) gr_broadcast_vec4_kernel(const float4* __restrict__ e4, float4* __restrict__ R4, int64_t T) {
    constexpr int64_t N4 = N >> 2;
    constexpr int64_t D4 = D >> 2;
    const int64_t i4 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= T * D4) return;
    const int64_t t = i4 / D4, d4 = (i4 - t * D4) % N4;
    R4[i4] = e4[t * N4 + d4];
}
