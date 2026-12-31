// Split module from engine/src/prefill/kernels.cu: hyper-connection (GR) kernels.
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
#if defined(__HIPCC__)
// In E-9 the two FP32 projections remain live through the mixer. Present their
// broadcast sum directly to both consumers instead of materializing T x HC x N.
// Only residual addressing changes: retain F-1's lane order and reduction.
template<bool View>
__device__ __forceinline__ void gr_norm_rs_body(
        const float* __restrict__ R, const float* __restrict__ embed,
        const float* __restrict__ w, float eps, float* __restrict__ rs_out,
        uint16_t* __restrict__ xn16, uint16_t* __restrict__ xn16_lo,
        int64_t ldx, int f16img, float* sh) {
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float rv[GRW_PER];
    float ss = 0.0f;
    int k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        // Force the same FP32 rounding boundary as the standalone broadcast store.
        const float x = View ? __fadd_rn(r[d], embed[(row / HC) * N + d]) : r[d];
        rv[k] = x;
        ss += x * x;
    }
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0 && rs_out != nullptr) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float v = rv[k] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
}
#if defined(__linux__)
__global__ void __launch_bounds__(256) draft_hc_norm_kernel(
        const float* __restrict__ h, const float* __restrict__ e,
        const float* __restrict__ w, float eps,
        float* __restrict__ rs, uint16_t* __restrict__ xn16) {
    __shared__ __align__(16) float sh[8];
    gr_norm_rs_body<true>(h, e, w, eps, rs, xn16, nullptr, D, 0, sh);
}
#endif
#endif
// F-1: the row scale only (and the BF16 image); gr_mix_r_kernel recomputes r * rs * w itself, in the same order,
// so the FP32 copy of the normalized rows (T x 10240 floats) is neither written nor read
__global__ void __launch_bounds__(256) gr_norm_rs_kernel(const float* __restrict__ R, const float* __restrict__ w, float eps,
                                  float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
                                  uint16_t* __restrict__ xn16_lo, int64_t ldx, int f16img) {
#if defined(__HIPCC__)
    __shared__ __align__(16) float sh[8];   // 256 threads = 8 x Wave32 on gfx1101
    gr_norm_rs_body<false>(R, nullptr, w, eps, rs_out, xn16, xn16_lo, ldx, f16img, sh);
#else
    __shared__ __align__(16) float sh[32];
    const int64_t row = blockIdx.x;                 // t * 4 + c
    const int c = (int) (row % HC);
    const float* r = R + row * N;
    const int64_t xo = (row / HC) * ldx + (int64_t) c * N;   // the BF16 image's row (token stride ldx)
    float ss = 0.0f;
    for (int d = threadIdx.x; d < N; d += blockDim.x) ss += r[d] * r[d];
    const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
    if (threadIdx.x == 0 && rs_out != nullptr) rs_out[row] = rs;
    for (int d = threadIdx.x; d < N; d += blockDim.x) {
        const float v = r[d] * rs * w[c * N + d];
        const uint16_t h = act16(v);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(v, h);
    }
#endif
}
template<bool View>
__device__ __forceinline__ void gr_mix_r_body(
        const float* __restrict__ R, const float* __restrict__ embed, const float* __restrict__ rs,
        const float* __restrict__ w, const float* __restrict__ g, float* __restrict__ mixed,
        uint16_t* __restrict__ mixed16, int64_t T, uint16_t* __restrict__ mixed_h,
        uint16_t* __restrict__ mixed16_lo) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    const float e = View ? embed[i] : 0.0f;  // reused for all HC streams
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const int64_t j = t * D + c * N + d;
        const float r = View ? __fadd_rn(R[j], e) : R[j];
        const float x = r * rs[t * HC + c] * w[c * N + d];   // gr_norm_kernel's value, bit for bit
        s = fmaf(x, sigm(g[j]), s);
    }
    s = gr_div_hc(s);
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
#if defined(__HIPCC__) && defined(__linux__)
__global__ void __launch_bounds__(256) draft_hc_mix_kernel(
        const float* __restrict__ h, const float* __restrict__ e,
        const float* __restrict__ rs, const float* __restrict__ w,
        const float* __restrict__ gated, uint16_t* __restrict__ mixed_h, int64_t T) {
    // Both K/V projections consume only mixed_h under the FP16 contract.
    gr_mix_r_body<true>(h, e, rs, w, gated, nullptr, nullptr, T, mixed_h, nullptr);
}
#endif
__global__ void __launch_bounds__(256) gr_mix_r_kernel(const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
                                const float* __restrict__ g, float* __restrict__ mixed, uint16_t* __restrict__ mixed16,
                                int64_t T, uint16_t* __restrict__ mixed_h, uint16_t* __restrict__ mixed16_lo) {
    gr_mix_r_body<false>(R, nullptr, rs, w, g, mixed, mixed16, T, mixed_h, mixed16_lo);
}
// F-2: gr_write_kernel for one row (t, c), then gr_norm_rs_kernel's reduction over it with the next half's norm
// weights - the same thread-to-element mapping (256 threads, stride 256) and block_sum, so rs and the BF16 image are
// the same bits, and R is not read back
template <bool R_F16 = false>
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
    void* r_void = R_F16
        ? static_cast<void*>(reinterpret_cast<uint16_t*>(R) + row * N)
        : static_cast<void*>(R + row * N);
    float* r = R + row * N;
    const int64_t xo = t * ldx + (int64_t) c * N;
    const float sc = 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c]));
    if constexpr ((N & 3) == 0) {
        constexpr uintptr_t kRMask = R_F16 ? 7u : 15u;
        if (((uintptr_t) r_void & kRMask) == 0 &&
            (((uintptr_t) (bo + t * N) | (uintptr_t) (w + c * N)) & 15u) == 0 &&
            (((uintptr_t) (xn16 + xo)) & 7u) == 0 && (xn16_lo == nullptr || (((uintptr_t) (xn16_lo + xo)) & 7u) == 0)) {
            constexpr int N4 = N / 4;
            float4* r4 = reinterpret_cast<float4*>(r_void);
            ushort4* rh4 = reinterpret_cast<ushort4*>(r_void);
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
                float4 rv;
                if constexpr (R_F16) {
                    const ushort4 ru = rh4[d4];
                    rv = make_float4(__half2float(__ushort_as_half(ru.x)),
                                     __half2float(__ushort_as_half(ru.y)),
                                     __half2float(__ushort_as_half(ru.z)),
                                     __half2float(__ushort_as_half(ru.w)));
                } else {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
                    typedef uint32_t gr_u4 __attribute__((ext_vector_type(4)));
                    const gr_u4 ru = __builtin_nontemporal_load(reinterpret_cast<const gr_u4*>(r4 + d4));
                    rv = make_float4(__uint_as_float(ru[0]), __uint_as_float(ru[1]),
                                     __uint_as_float(ru[2]), __uint_as_float(ru[3]));
#else
                    rv = r4[d4];
#endif
                }
                const float4 bv = bo4[d4];
                const float4 xv = make_float4(fmaf(bv.x, sc, rv.x), fmaf(bv.y, sc, rv.y),
                                              fmaf(bv.z, sc, rv.z), fmaf(bv.w, sc, rv.w));
                if constexpr (R_F16) {
                    rh4[d4] = make_ushort4(__half_as_ushort(__float2half_rn(xv.x)),
                                           __half_as_ushort(__float2half_rn(xv.y)),
                                           __half_as_ushort(__float2half_rn(xv.z)),
                                           __half_as_ushort(__float2half_rn(xv.w)));
                } else {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
                    typedef uint32_t gr_u4 __attribute__((ext_vector_type(4)));
                    const gr_u4 xu = {__float_as_uint(xv.x), __float_as_uint(xv.y),
                                      __float_as_uint(xv.z), __float_as_uint(xv.w)};
                    __builtin_nontemporal_store(xu, reinterpret_cast<gr_u4*>(r4 + d4));
#else
                    r4[d4] = xv;
#endif
                }
                v[k] = xv;
                reinterpret_cast<float4*>(xs)[d4] = xv;
            }
            __syncthreads();
            float ss = 0.0f;
#pragma unroll
            for (int d = threadIdx.x; d < N; d += 256) ss += xs[d] * xs[d];
            const float rs = rsqrtf(block_sum(ss, sh) / (float) N + eps);
            if (threadIdx.x == 0 && rs_out != nullptr) rs_out[row] = rs;
            k = 0;
#pragma unroll
            for (int d4 = threadIdx.x; d4 < N4; d4 += 256, ++k) {
                const float4 wv = w4[d4];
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
    if (threadIdx.x == 0 && rs_out != nullptr) rs_out[row] = rs;
    k = 0;
#pragma unroll
    for (int d = threadIdx.x; d < N; d += 256, ++k) {
        const float x = v[k] * rs * w[c * N + d];
        const uint16_t h = act16(x);
        xn16[xo + d] = f16img ? bf_to_hf_conv(h) : h;
        if (xn16_lo) xn16_lo[xo + d] = bf_lo(x, h);
    }
}

// Session 10 Wave 1B (Lean 4 Theorem 58): 4-stream single-block HC write+norm_rs for gfx1101.
// 1 block per token t: reads bo[t] ONCE into registers across all HC=4 streams (4x less bo traffic),
// eliminates 8 KiB xs[2048] LDS + extra barrier (32 B LDS -> 16 WGs/CU), keeps 128-bit NT R load/store.
#if defined(__HIPCC__)
template <int Width, int Streams>
__global__ void __launch_bounds__(256, 4) gr_write_norm_rs_4s_kernel(
    float* __restrict__ R, const float* __restrict__ bo,
    const float* __restrict__ inj, int64_t inj_ld,
    const float* __restrict__ w, float eps,
    float* __restrict__ rs_out, uint16_t* __restrict__ xn16,
    int64_t ldx, int f16img) {
    static_assert(Width == N && Streams == HC && Width == 2048 && Streams == 4, "gr_write_norm_rs_4s_kernel expects N=2048, HC=4");
    __shared__ __align__(16) float sh[Streams][8];
    const int64_t t = blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const float4* bo4 = reinterpret_cast<const float4*>(bo + t * Width);
    const float4 bv0 = bo4[tid];
    const float4 bv1 = bo4[tid + 256];
    float sc_arr[Streams];
#pragma unroll
    for (int c = 0; c < Streams; ++c) {
        sc_arr[c] = 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c]));
    }
    const int64_t r_base = t * Streams * Width;
    const int64_t x_base = t * ldx;
    float4 xv0[Streams], xv1[Streams];
    // Phase 1: stream all Streams=4 residual rows with full GDDR6 MLP, write R back NT, reduce per-wave ss.
#pragma unroll
    for (int c = 0; c < Streams; ++c) {
        const float sc = sc_arr[c];
        float4* r4 = reinterpret_cast<float4*>(R + r_base + (int64_t) c * Width);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
        typedef uint32_t gr_u4 __attribute__((ext_vector_type(4)));
        const gr_u4 ru0 = __builtin_nontemporal_load(reinterpret_cast<const gr_u4*>(r4 + tid));
        const gr_u4 ru1 = __builtin_nontemporal_load(reinterpret_cast<const gr_u4*>(r4 + tid + 256));
        const float4 rv0 = make_float4(__uint_as_float(ru0[0]), __uint_as_float(ru0[1]),
                                       __uint_as_float(ru0[2]), __uint_as_float(ru0[3]));
        const float4 rv1 = make_float4(__uint_as_float(ru1[0]), __uint_as_float(ru1[1]),
                                       __uint_as_float(ru1[2]), __uint_as_float(ru1[3]));
#else
        const float4 rv0 = r4[tid];
        const float4 rv1 = r4[tid + 256];
#endif
        xv0[c] = make_float4(fmaf(bv0.x, sc, rv0.x), fmaf(bv0.y, sc, rv0.y),
                             fmaf(bv0.z, sc, rv0.z), fmaf(bv0.w, sc, rv0.w));
        xv1[c] = make_float4(fmaf(bv1.x, sc, rv1.x), fmaf(bv1.y, sc, rv1.y),
                             fmaf(bv1.z, sc, rv1.z), fmaf(bv1.w, sc, rv1.w));
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
        const gr_u4 xu0 = {__float_as_uint(xv0[c].x), __float_as_uint(xv0[c].y),
                           __float_as_uint(xv0[c].z), __float_as_uint(xv0[c].w)};
        const gr_u4 xu1 = {__float_as_uint(xv1[c].x), __float_as_uint(xv1[c].y),
                           __float_as_uint(xv1[c].z), __float_as_uint(xv1[c].w)};
        __builtin_nontemporal_store(xu0, reinterpret_cast<gr_u4*>(r4 + tid));
        __builtin_nontemporal_store(xu1, reinterpret_cast<gr_u4*>(r4 + tid + 256));
#else
        r4[tid] = xv0[c];
        r4[tid + 256] = xv1[c];
#endif
        float ss = fmaf(xv0[c].x, xv0[c].x, fmaf(xv0[c].y, xv0[c].y, fmaf(xv0[c].z, xv0[c].z, xv0[c].w * xv0[c].w)));
        ss = fmaf(xv1[c].x, xv1[c].x, fmaf(xv1[c].y, xv1[c].y, fmaf(xv1[c].z, xv1[c].z, fmaf(xv1[c].w, xv1[c].w, ss))));
        ss += __shfl_xor(ss, 16, 32);
        ss += __shfl_xor(ss, 8, 32);
        ss += __shfl_xor(ss, 4, 32);
        ss += __shfl_xor(ss, 2, 32);
        ss += __shfl_xor(ss, 1, 32);
        if (lane == 0) sh[c][wave] = ss;
    }
    // Single block barrier for all 4 streams!
    __syncthreads();
    // Phase 2: finalize rs for all 4 streams and emit packed xn16.
#pragma unroll
    for (int c = 0; c < Streams; ++c) {
        const float tot = (sh[c][0] + sh[c][1]) + (sh[c][2] + sh[c][3]) +
                          (sh[c][4] + sh[c][5]) + (sh[c][6] + sh[c][7]);
        const float rs = rsqrtf(tot * (1.0f / (float) Width) + eps);
        if (tid == 0 && rs_out != nullptr) rs_out[t * Streams + c] = rs;
        const float4* w4 = reinterpret_cast<const float4*>(w + (int64_t) c * Width);
        uint2* x4 = reinterpret_cast<uint2*>(xn16 + x_base + (int64_t) c * Width);
        const float4 wv0 = w4[tid];
        const float4 wv1 = w4[tid + 256];
        {
            const float y0 = xv0[c].x * rs * wv0.x, y1 = xv0[c].y * rs * wv0.y;
            const float y2 = xv0[c].z * rs * wv0.z, y3 = xv0[c].w * rs * wv0.w;
            const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
            const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
            const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
            const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
            const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
            x4[tid] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
        }
        {
            const float y0 = xv1[c].x * rs * wv1.x, y1 = xv1[c].y * rs * wv1.y;
            const float y2 = xv1[c].z * rs * wv1.z, y3 = xv1[c].w * rs * wv1.w;
            const uint16_t h0 = act16(y0), h1 = act16(y1), h2 = act16(y2), h3 = act16(y3);
            const uint16_t o0 = f16img ? bf_to_hf_conv(h0) : h0;
            const uint16_t o1 = f16img ? bf_to_hf_conv(h1) : h1;
            const uint16_t o2 = f16img ? bf_to_hf_conv(h2) : h2;
            const uint16_t o3 = f16img ? bf_to_hf_conv(h3) : h3;
            x4[tid + 256] = make_uint2((uint32_t) o0 | ((uint32_t) o1 << 16), (uint32_t) o2 | ((uint32_t) o3 << 16));
        }
    }
}
#endif

// Session 11 Part 15 Track 3 (opt-in STRATA_PF_GR_UPMIX_4S=1, default 0):
// 4-stream single-block HC upmix for gfx1101 (Wave32).
// Consolidates all HC=4 streams of token t into 1 block: loads lo16[t, k] ONCE into registers
// across all 4 streams (4x less lo16 traffic vs 4 separate per-stream blocks), uses 128-bit
// vectorized loads on lo16/w_up, optional nontemporal loads on R, 0 B LDS (<= 32 B, zero
// __syncthreads barriers), and exact PR #39 H07 nullptr guard on `mixed` / `mixed16` / `mixed_h`.
// Note: gr_upmix_v2_kernel (kernels_moe_qsa.cuh) is a WMMA GEMM that already fuses HC=4 streams
// using 27 KiB LDS; keep STRATA_PF_GR_UPMIX_4S=0 by default until gfx1101 A/B benchmarked.
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
__device__ __forceinline__ float gr_upmix_4s_u16_to_f32(uint16_t u, bool f16) {
    return f16 ? __half2float(__ushort_as_half(u)) : __uint_as_float((uint32_t) u << 16);
}

__device__ __forceinline__ float gr_upmix_4s_load_r(const float* p, bool nt_r) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    if (nt_r) return __builtin_nontemporal_load(p);
#else
    (void) nt_r;
#endif
    return *p;
}

template <bool NT_R, bool F16>
__global__ void __launch_bounds__(256, 4) gr_upmix_4s_kernel(
    const uint16_t* __restrict__ lo16, const uint16_t* __restrict__ wu,
    const float* __restrict__ R, const float* __restrict__ rs, const float* __restrict__ w,
    float* __restrict__ mixed, uint16_t* __restrict__ mixed16, uint16_t* __restrict__ mixed_h,
    int64_t T) {
    if (T <= 0) return;
    static_assert(HC == 4, "gr_upmix_4s_kernel expects HC == 4");
    const int64_t t = (int64_t) blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const uint16_t* a_row = lo16 + t * LR;
    const float* rsb = rs + t * HC;
    const bool vec_k = ((LR & 7) == 0) &&
                       (((reinterpret_cast<uintptr_t>(a_row) | reinterpret_cast<uintptr_t>(wu)) & 15u) == 0u);

    for (int d = tid; d < N; d += blockDim.x) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        const uint16_t* b0 = wu + (size_t) (0 * N + d) * LR;
        const uint16_t* b1 = wu + (size_t) (1 * N + d) * LR;
        const uint16_t* b2 = wu + (size_t) (2 * N + d) * LR;
        const uint16_t* b3 = wu + (size_t) (3 * N + d) * LR;

        if (vec_k) {
            const uint4* a4 = reinterpret_cast<const uint4*>(a_row);
            const uint4* b04 = reinterpret_cast<const uint4*>(b0);
            const uint4* b14 = reinterpret_cast<const uint4*>(b1);
            const uint4* b24 = reinterpret_cast<const uint4*>(b2);
            const uint4* b34 = reinterpret_cast<const uint4*>(b3);
            const int lr8 = LR >> 3;
            for (int k8 = 0; k8 < lr8; ++k8) {
                // Single 128-bit read of lo16[t, k..k+7], reused across all HC=4 streams.
                const uint4 av = a4[k8];
                const uint4 v0 = b04[k8];
                const uint4 v1 = b14[k8];
                const uint4 v2 = b24[k8];
                const uint4 v3 = b34[k8];
                const uint32_t ap[4] = {av.x, av.y, av.z, av.w};
                const uint32_t bp0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t bp1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t bp2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t bp3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float af0 = gr_upmix_4s_u16_to_f32((uint16_t) (ap[i] & 0xffffu), false);
                    const float af1 = gr_upmix_4s_u16_to_f32((uint16_t) (ap[i] >> 16), false);
                    const float bf0_0 = gr_upmix_4s_u16_to_f32((uint16_t) (bp0[i] & 0xffffu), F16);
                    const float bf0_1 = gr_upmix_4s_u16_to_f32((uint16_t) (bp0[i] >> 16), F16);
                    const float bf1_0 = gr_upmix_4s_u16_to_f32((uint16_t) (bp1[i] & 0xffffu), F16);
                    const float bf1_1 = gr_upmix_4s_u16_to_f32((uint16_t) (bp1[i] >> 16), F16);
                    const float bf2_0 = gr_upmix_4s_u16_to_f32((uint16_t) (bp2[i] & 0xffffu), F16);
                    const float bf2_1 = gr_upmix_4s_u16_to_f32((uint16_t) (bp2[i] >> 16), F16);
                    const float bf3_0 = gr_upmix_4s_u16_to_f32((uint16_t) (bp3[i] & 0xffffu), F16);
                    const float bf3_1 = gr_upmix_4s_u16_to_f32((uint16_t) (bp3[i] >> 16), F16);
                    acc0 = fmaf(af0, bf0_0, acc0);
                    acc0 = fmaf(af1, bf0_1, acc0);
                    acc1 = fmaf(af0, bf1_0, acc1);
                    acc1 = fmaf(af1, bf1_1, acc1);
                    acc2 = fmaf(af0, bf2_0, acc2);
                    acc2 = fmaf(af1, bf2_1, acc2);
                    acc3 = fmaf(af0, bf3_0, acc3);
                    acc3 = fmaf(af1, bf3_1, acc3);
                }
            }
        } else {
            for (int k = 0; k < LR; ++k) {
                const float af = gr_upmix_4s_u16_to_f32(a_row[k], false);
                acc0 = fmaf(af, gr_upmix_4s_u16_to_f32(b0[k], F16), acc0);
                acc1 = fmaf(af, gr_upmix_4s_u16_to_f32(b1[k], F16), acc1);
                acc2 = fmaf(af, gr_upmix_4s_u16_to_f32(b2[k], F16), acc2);
                acc3 = fmaf(af, gr_upmix_4s_u16_to_f32(b3[k], F16), acc3);
            }
        }

        const float* rb = R + t * D + d;
        const float r0 = gr_upmix_4s_load_r(rb + 0 * N, NT_R);
        const float r1 = gr_upmix_4s_load_r(rb + 1 * N, NT_R);
        const float r2 = gr_upmix_4s_load_r(rb + 2 * N, NT_R);
        const float r3 = gr_upmix_4s_load_r(rb + 3 * N, NT_R);
        const float w0 = w[(size_t) 0 * N + d];
        const float w1 = w[(size_t) 1 * N + d];
        const float w2 = w[(size_t) 2 * N + d];
        const float w3 = w[(size_t) 3 * N + d];

        float s = fmaf(r0 * rsb[0] * w0, sigm(acc0), 0.0f);
        s = fmaf(r1 * rsb[1] * w1, sigm(acc1), s);
        s = fmaf(r2 * rsb[2] * w2, sigm(acc2), s);
        s = fmaf(r3 * rsb[3] * w3, sigm(acc3), s);
        s = gr_div_hc(s);
        if (mixed) mixed[t * N + d] = s;
        if (mixed16) mixed16[t * N + d] = act16(s);
        if (mixed_h) mixed_h[t * N + d] = hf(s);
    }
}
#endif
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
        __syncthreads();
        if (threadIdx.x < 32) {
            float p = threadIdx.x < 8 ? part[threadIdx.x] : 0.0f;
            p = warp_sum(p);
            if (threadIdx.x == 0) part[0] = p;
        }
        __syncthreads();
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
    if (threadIdx.x == 0 && rs_out != nullptr) rs_out[row] = rs;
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
    if (mixed) mixed[i] = s;
    if (mixed16) {
        const uint16_t h = act16(s);
        mixed16[i] = h;
        if (mixed16_lo) mixed16_lo[i] = bf_lo(s, h);
    }
    if (mixed_h) mixed_h[i] = hf(s);
}
__global__ void __launch_bounds__(256) gr_write_kernel(float* __restrict__ R, const float* __restrict__ bo, const float* __restrict__ inj,
                                int64_t inj_ld, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, c = (i % D) / N, d = i % N;
    R[i] = fmaf(bo[t * N + d], 2.0f * sigm(gr_div_hc(inj[t * inj_ld + c])), R[i]);
}
__global__ void __launch_bounds__(256) gr_broadcast_kernel(const float* __restrict__ e, float* __restrict__ R, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * D) return;
    const int64_t t = i / D, d = i % N;
    R[i] = e[t * N + d];
}
