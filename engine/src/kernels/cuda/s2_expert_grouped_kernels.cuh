#pragma once
// src/kernels/cuda/s2_expert_grouped_kernels.cuh
// Split from engine/src/kernels/cuda/s2_expert_grouped.cu (Wave 24 modular split).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive device helpers and kernels
// for grouped S2 MoE experts: pure Wave32 DPP (permlanex16 + mov_dpp), sudot4 (v_dot4_i32_iu8),
// WGP-safe lgkmcnt(0)-only LDS barriers, tuned __launch_bounds__, and SoA LDS staging.

__device__ __forceinline__ float f16_at(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}

// fp16 at an even address, one 16-bit load (`f16_at` reads it as two bytes); same value.
__device__ __forceinline__ float f16_ld(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const unsigned short*) p));
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_S2_GRP_DPP_W32 1
#else
#define STRATA_S2_GRP_DPP_W32 0
#endif

// RDNA3 (gfx1101) WGP-safe lgkmcnt(0)-only LDS barrier: avoids draining in-flight VMEM loads;
// falls back to __syncthreads() on CUDA.
__device__ __forceinline__ void s2_sync_lds() {
    STRATA_HIP_LDS_BARRIER();
}

// RDNA3 (gfx1101) signed 4xINT8 dot product via sudot4 -> v_dot4_i32_iu8; STRATA_DP4A on CUDA.
__device__ __forceinline__ int s2_dp4a(int a, int b, int c) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) ||     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) ||     defined(__gfx1153__) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1250__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return STRATA_DP4A(a, b, c);
#endif
}

// Pure Wave32 DPP reduction (permlanex16 + mov_dpp row_xmask) on gfx1101; __shfl_down_sync on CUDA.
__device__ __forceinline__ float warp_sum(float v) {
#if STRATA_S2_GRP_DPP_W32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, true));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off);
    return v;
#endif
}

// 16-lane half-Wave32 DPP sum reduction (zero permlanex16): lanes 0..15 and 16..31 reduce independently.
__device__ __forceinline__ float warp_sum_16(float v) {
#if STRATA_S2_GRP_DPP_W32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, true));
    return v;
#else
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off, 16);
    return v;
#endif
}

__device__ __forceinline__ float warp_max_xor(float v) {
#if STRATA_S2_GRP_DPP_W32
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), 0x161, 0xf, 0xf, false)));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kWarpFullMask, v, off));
    return v;
#endif
}

// Expand 4 packed 2-bit codes in one byte into 4 byte lanes for `s2_dp4a`.
__device__ __forceinline__ int expand_byte_codes(unsigned cbyte) {
    return (int) ((cbyte & 3u) | (((cbyte >> 2) & 3u) << 8) | (((cbyte >> 4) & 3u) << 16) |
                  (((cbyte >> 6) & 3u) << 24));
}

// Stage 32 int8 activations from a `block_q8_0` into 8 aligned 32-bit words in SoA layout
// (`dst_base[w * nc + c]`) so consecutive lanes access consecutive LDS banks with 0 bank conflicts.
__device__ __forceinline__ void stage_q8_words_soa(const uint8_t* __restrict__ xb, int* dst_base, int nc, int c) {
    const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        int v;
        memcpy(&v, q + 4 * w, 4);
        dst_base[w * nc + c] = v;
    }
}

/// ONE S2 ROW AGAINST A Q8_0 ACTIVATION, WARP-WIDE.
__device__ __forceinline__ float row_dot_s2_q8(const uint8_t* __restrict__ codes,
                                               const uint8_t* __restrict__ scales,
                                               const uint8_t* __restrict__ x_q8_0, int n_chunks, int lane,
                                               const float* __restrict__ x_scales = nullptr) {
    float acc = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        const uint8_t* cb = codes + (size_t) c * 8;             // 8 code bytes = 32 elements
        const uint8_t* xb = x_q8_0 + (size_t) c * 34;           // one block_q8_0
        const float dx = x_scales ? x_scales[c] : f16_at(xb);
        const int8_t* xq = (const int8_t*) (xb + 2);

        int s = 0;      // sum of code * x
        int hx = 0;     // sum of x
        const int ones = 0x01010101;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cw = expand_byte_codes(cb[j]);
            int xw;
            memcpy(&xw, xq + 4 * j, 4);
            s = s2_dp4a(cw, xw, s);
            hx = s2_dp4a(ones, xw, hx);
        }
        const float dw = f16_at(scales + (size_t) (c >> 1) * 2);
        acc += dw * dx * (float) (s - hx);
    }
    return acc;
}

/// GATE AND UP, ONE WARP PER ROW (gate-major output).
__global__ void __launch_bounds__(THREADS, 2)
gu_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
          long long blob_bytes, const uint8_t* __restrict__ x_q8_0,
          const float* __restrict__ x_scales, float* __restrict__ gate_up, int n_hits,
          const int32_t* __restrict__ d_count = nullptr,
          const int32_t* __restrict__ dst_index = nullptr, int tok_div = 0) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long slot = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long rows_per_hit = 2LL * FF;
    const long long total = (long long) n_hits * rows_per_hit;
    if (slot >= total) return;
    const int h = (int) (slot / rows_per_hit);
    if (d_count != nullptr && h >= *d_count) return;
    const int i = (int) (slot % rows_per_hit);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    if (tok_div > 0) {
        const int tok = dst_index[h] / tok_div;
        x_q8_0 += (size_t) tok * (size_t) (H / 32) * 34;
        if (x_scales != nullptr) x_scales += (size_t) tok * (size_t) (H / 32);
    }
    const float acc = row_dot_s2_q8(blob + (size_t) i * ROW_GU,
                                    blob + O_GU_SCALES + (size_t) i * SC_GU * 2, x_q8_0, H / 32, lane, x_scales);
    const float s = warp_sum(acc);
    if (lane != 0) return;
    const int r = i >> 1;
    const size_t base = (i & 1) ? ((size_t) n_hits * FF + (size_t) h * FF) : ((size_t) h * FF);
    gate_up[base + (size_t) r] = s;
}

__device__ __forceinline__ float s2_swiglu_op(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__global__ void __launch_bounds__(THREADS, 4) swiglu_kernel(float* __restrict__ gate_up, long long n_pairs) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    gate_up[i] = s2_swiglu_op(gate_up[i], gate_up[n_pairs + i]);
}

__global__ void __launch_bounds__(THREADS, 4) swiglu_vec4_kernel(float4* __restrict__ gate_up4, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 g = gate_up4[i];
    const float4 u = gate_up4[n4 + i];
    gate_up4[i] = make_float4(s2_swiglu_op(g.x, u.x), s2_swiglu_op(g.y, u.y),
                              s2_swiglu_op(g.z, u.z), s2_swiglu_op(g.w, u.w));
}

__global__ void __launch_bounds__(THREADS, 4)
swiglu_quantize_q8_0_scaled_kernel(float* __restrict__ gate_up, long long n_pairs,
                                   uint8_t* __restrict__ blocks, float* __restrict__ scales) {
    const long long n_blocks = n_pairs >> 5;
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const long long idx = b * 32 + lane;
    const float xv = s2_swiglu_op(gate_up[idx], gate_up[n_pairs + idx]);
    gate_up[idx] = xv;
    uint8_t* out = blocks + b * 34;

    const float amax = warp_max_xor(fabsf(xv));
    const float s = amax > 0.f ? amax * (1.0f / 127.0f) : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    if (lane == 0) {
        scales[b] = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    const float t = xv * inv;
    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + lane] = (uint8_t) (int8_t) v;
}

/// DOWN, ONE WARP PER ROW.
__global__ void __launch_bounds__(THREADS, 2)
down_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
            const int32_t* __restrict__ dst_index, long long blob_bytes,
            const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
            float* __restrict__ out, int n_hits, const int32_t* __restrict__ d_count = nullptr) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long row = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * H;
    if (row >= total) return;
    const int h = (int) (row / H);
    if (d_count != nullptr && h >= *d_count) return;
    const int r = (int) (row % H);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    const uint8_t* xb = h_q8_0 + (size_t) h * (size_t) (FF / 32) * 34;
    const float acc = row_dot_s2_q8(blob + O_D_CODES + (size_t) r * ROW_D,
                                    blob + O_D_SCALES + (size_t) r * SC_D * 2, xb, FF / 32, lane,
                                    h_scales ? h_scales + (size_t) h * (size_t) (FF / 32) : nullptr);
    const float s = warp_sum(acc);
    if (lane == 0) out[(size_t) dst_index[h] * H + r] = s;
}

// A chunk's two code words as the eight `s2_dp4a` operands that pair with `X[0..7]`.
__device__ __forceinline__ void expand_codes(uint2 cb, int m[8]) {
    const unsigned M = 0x03030303u;
    m[0] = (int) (cb.x & M);
    m[1] = (int) ((cb.x >> 2) & M);
    m[2] = (int) ((cb.x >> 4) & M);
    m[3] = (int) ((cb.x >> 6) & M);
    m[4] = (int) (cb.y & M);
    m[5] = (int) ((cb.y >> 2) & M);
    m[6] = (int) ((cb.y >> 4) & M);
    m[7] = (int) ((cb.y >> 6) & M);
}

// The 32 int8 of the `block_q8_0` at `xb` regrouped into `X[0..7]` and their sum `hx`.
// Uses 128-bit `uint4` coalesced loads when `p` is 16-byte aligned, falling back to 32-bit loads.
__device__ __forceinline__ int load_x_chunk(const uint8_t* __restrict__ xb, int X[8]) {
    const uint8_t* q = xb + 2;
    const int off = (int) ((uintptr_t) q & 3);
    const unsigned* p = (const unsigned*) (q - off);
    const unsigned sh = (unsigned) off * 8;
    unsigned v[9];
    if (((uintptr_t) p & 15u) == 0) {
        const uint4 v0 = *reinterpret_cast<const uint4*>(p);
        const uint4 v1 = *reinterpret_cast<const uint4*>(p + 4);
        v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
        v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = p[j];
    }
    v[8] = off != 0 ? p[8] : 0u;
    unsigned n[8];
    int hx = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] = (unsigned) ((((unsigned long long) v[j + 1] << 32) | v[j]) >> sh);
        hx = s2_dp4a(0x01010101, (int) n[j], hx);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned t0 = __byte_perm(n[4 * h], n[4 * h + 1], 0x5140);      // a0 b0 a1 b1
        const unsigned t1 = __byte_perm(n[4 * h], n[4 * h + 1], 0x7362);      // a2 b2 a3 b3
        const unsigned t2 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x5140);  // c0 d0 c1 d1
        const unsigned t3 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x7362);  // c2 d2 c3 d3
        X[4 * h + 0] = (int) __byte_perm(t0, t2, 0x5410);                    // a0 b0 c0 d0
        X[4 * h + 1] = (int) __byte_perm(t0, t2, 0x7632);                    // a1 b1 c1 d1
        X[4 * h + 2] = (int) __byte_perm(t1, t3, 0x5410);                    // a2 b2 c2 d2
        X[4 * h + 3] = (int) __byte_perm(t1, t3, 0x7632);                    // a3 b3 c3 d3
    }
    return hx;
}

__device__ __forceinline__ int chunk_s(const int m[8], const int X[8]) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = s2_dp4a(m[j], X[j], s);
    return s;
}

__device__ __forceinline__ void load_staged_x(const int* __restrict__ xs_w, int stride, int at, int X[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) X[j] = xs_w[j * stride + at];
}

/// `gu_kernel`, new: ONE WARP PER (gate, up) PAIR.
__global__ void __launch_bounds__(THREADS, 2)
gu_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
               long long blob_bytes, const uint8_t* __restrict__ x_q8_0,
               const float* __restrict__ x_scales, float* __restrict__ gate_up, int n_hits,
               const int32_t* __restrict__ d_count, const int32_t* __restrict__ dst_index,
               int tok_div) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long pair = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * FF;
    if (pair >= total) return;
    const int h = (int) (pair / FF);
    if (d_count != nullptr && h >= *d_count) return;
    const int r = (int) (pair % FF);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    if (tok_div > 0) {
        const int tok = dst_index[h] / tok_div;
        x_q8_0 += (size_t) tok * (size_t) (H / 32) * 34;
        if (x_scales != nullptr) x_scales += (size_t) tok * (size_t) (H / 32);
    }
    const uint8_t* codes = blob + (size_t) (2 * r) * ROW_GU;
    const uint8_t* scales = blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int c = lane; c < H / 32; c += 32) {
        const uint8_t* xb = x_q8_0 + (size_t) c * 34;
        const float dx = x_scales ? x_scales[c] : f16_ld(xb);
        int X[8], m[8];
        const int hx = load_x_chunk(xb, X);
        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m);
        const float dw_g = f16_ld(scales + (size_t) (c >> 1) * 2);
        acc_g += dw_g * dx * (float) (chunk_s(m, X) - hx);
        expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m);
        const float dw_u = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
        acc_u += dw_u * dx * (float) (chunk_s(m, X) - hx);
    }
    const float sg = warp_sum(acc_g);
    const float su = warp_sum(acc_u);
    if (lane != 0) return;
    gate_up[(size_t) h * FF + (size_t) r] = sg;
    gate_up[(size_t) n_hits * FF + (size_t) h * FF + (size_t) r] = su;
}

/// `down_kernel`, new: ONE WARP PER PAIR OF ROWS `r, r + 1` of one hit.
__global__ void __launch_bounds__(THREADS, 2)
down_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
                 const int32_t* __restrict__ dst_index, long long blob_bytes,
                 const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                 float* __restrict__ out, int n_hits, const int32_t* __restrict__ d_count) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long pair = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * (H / 2);
    if (pair >= total) return;
    const int h = (int) (pair / (H / 2));
    if (d_count != nullptr && h >= *d_count) return;
    const int r = 2 * (int) (pair % (H / 2));
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    const uint8_t* xrow = h_q8_0 + (size_t) h * (size_t) (FF / 32) * 34;
    const float* xs = h_scales ? h_scales + (size_t) h * (size_t) (FF / 32) : nullptr;
    const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
    const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane; c < FF / 32; c += 32) {
        const uint8_t* xb = xrow + (size_t) c * 34;
        const float dx = xs ? xs[c] : f16_ld(xb);
        int X[8], m[8];
        const int hx = load_x_chunk(xb, X);
        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m);
        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
        acc0 += dw0 * dx * (float) (chunk_s(m, X) - hx);
        expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m);
        const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
        acc1 += dw1 * dx * (float) (chunk_s(m, X) - hx);
    }
    const float s0 = warp_sum(acc0);
    const float s1 = warp_sum(acc1);
    if (lane != 0) return;
    const size_t o = (size_t) dst_index[h] * H + (size_t) r;
    out[o] = s0;
    out[o + 1] = s1;
}

// Lane 15 RDNA3 Wave32 half-wave down projection for FF/32 <= 16 (q4_lite FF=512 -> NC=16):
// Packs 2 row-pairs (4 output rows) per Wave32 so lanes 0..15 and 16..31 both run at 100% ALU utilization.
__global__ void __launch_bounds__(THREADS, 4)
down_pair_w32_half_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
                          const int32_t* __restrict__ dst_index, long long blob_bytes,
                          const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                          float* __restrict__ out, int n_hits, const int32_t* __restrict__ d_count) {
    constexpr int NC = FF / 32;
    static_assert(NC <= 16, "down_pair_w32_half_kernel requires FF/32 <= 16");
    const int lane = threadIdx.x & 31;
    const int half = lane >> 4;
    const int c = lane & 15;
    const int half_warps_per_block = (int) (blockDim.x >> 4);
    const long long pair = (long long) blockIdx.x * half_warps_per_block + ((threadIdx.x >> 5) * 2 + half);
    const long long total = (long long) n_hits * (H / 2);
    if (pair >= total) return;
    const int h = (int) (pair / (H / 2));
    if (d_count != nullptr && h >= *d_count) return;
    const int r = 2 * (int) (pair % (H / 2));

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    const uint8_t* xrow = h_q8_0 + (size_t) h * (size_t) NC * 34;
    const float* xs = h_scales ? h_scales + (size_t) h * (size_t) NC : nullptr;
    const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
    const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    if (c < NC) {
        const uint8_t* xb = xrow + (size_t) c * 34;
        const float dx = xs ? xs[c] : f16_ld(xb);
        int X[8], m[8];
        const int hx = load_x_chunk(xb, X);
        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m);
        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
        acc0 = fmaf(dw0 * dx, (float) (chunk_s(m, X) - hx), acc0);
        expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m);
        const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
        acc1 = fmaf(dw1 * dx, (float) (chunk_s(m, X) - hx), acc1);
    }
    const float s0 = warp_sum_16(acc0);
    const float s1 = warp_sum_16(acc1);
    if (c == 0) {
        const size_t o = (size_t) dst_index[h] * H + (size_t) r;
        out[o] = s0;
        out[o + 1] = s1;
    }
}

__global__ void __launch_bounds__(THREADS, 4)
activation_correction_kernel(const uint8_t* __restrict__ q8, const float* __restrict__ scales,
                             float* __restrict__ hx, int chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const int8_t* q = (const int8_t*) (q8 + (size_t) c * 34 + 2);
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int xw;
        memcpy(&xw, q + 4 * j, 4);
        sum = s2_dp4a(0x01010101, xw, sum);
    }
    hx[c] = __fmul_rn(scales[c], (float) sum);
}

__device__ __forceinline__ int dot4(const uint8_t* codes, const int8_t* q) {
    const int cw = expand_byte_codes(*codes);
    int xw;
    memcpy(&xw, q, sizeof xw);
    return s2_dp4a(cw, xw, 0);
}

__device__ __forceinline__ float row_dot_cpu_order(const uint8_t* codes, const uint8_t* scales,
                                                   const uint8_t* xq, const float* xs,
                                                   const float* hx, int blocks, int lane) {
    float acc = 0.0f;
    float corr = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float d = f16_at(scales + 2 * b);
        const int lo = dot4(codes + b * 16 + lane,
                            (const int8_t*) (xq + (size_t) (2 * b) * 34 + 2) + lane * 4);
        const int hi = dot4(codes + b * 16 + 8 + lane,
                            (const int8_t*) (xq + (size_t) (2 * b + 1) * 34 + 2) + lane * 4);
        acc = __fmaf_rn(__fmul_rn(d, xs[2 * b]), (float) lo, acc);
        acc = __fmaf_rn(__fmul_rn(d, xs[2 * b + 1]), (float) hi, acc);
        if (lane == 0)
            corr = __fadd_rn(corr, __fmul_rn(d, __fadd_rn(hx[2 * b], hx[2 * b + 1])));
    }
    // _mm_add_ps(low128, high128), then two _mm_hadd_ps. The pair order is 4, 1, 2.
#if STRATA_S2_GRP_DPP_W32
    acc = __fadd_rn(acc, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(acc), 0x164, 0xf, 0xf, true)));
    acc = __fadd_rn(acc, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(acc), 0x161, 0xf, 0xf, true)));
    acc = __fadd_rn(acc, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(acc), 0x162, 0xf, 0xf, true)));
#else
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 1, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 2, 8));
#endif
    return __fsub_rn(acc, corr);  // Only lane zero is consumed.
}

template <bool DOWN>
__global__ void __launch_bounds__(THREADS, 2)
cpu_order_projection_kernel(const uint8_t* blob_base, const int32_t* slots,
                            const int32_t* destinations, long long blob_bytes,
                            const uint8_t* xq, const float* xs, const float* hx,
                            float* out, int n_hits) {
    constexpr int rows_per_hit = DOWN ? H : 2 * FF;
    const int row = blockIdx.x * (blockDim.x >> 3) + (threadIdx.x >> 3);
    if (row >= n_hits * rows_per_hit) return;
    const int h = row / rows_per_hit;
    const int r = row % rows_per_hit;
    const int lane = threadIdx.x & 7;
    const uint8_t* blob = blob_base + (size_t) slots[h] * (size_t) blob_bytes;
    const int chunks_offset = DOWN ? h * (FF / 32) : 0;
    const uint8_t* codes = DOWN ? blob + O_D_CODES + (size_t) r * ROW_D : blob + (size_t) r * ROW_GU;
    const uint8_t* scales = DOWN ? blob + O_D_SCALES + (size_t) r * SC_D * 2
                                 : blob + O_GU_SCALES + (size_t) r * SC_GU * 2;
    const float value = row_dot_cpu_order(codes, scales, xq + (size_t) chunks_offset * 34,
                                          xs + chunks_offset, hx + chunks_offset,
                                          DOWN ? SC_D : SC_GU, lane);
    if (lane != 0) return;
    if (DOWN) out[(size_t) destinations[h] * H + r] = value;
    else out[((r & 1) ? (size_t) n_hits * FF : 0) + (size_t) h * FF + (r >> 1)] = value;
}

__global__ void __launch_bounds__(THREADS, 4) cpu_order_swiglu_kernel(float* gu, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float g = gu[i];
    const float eg = expf(-g);
    gu[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, eg)), gu[pairs + i]);
}

__global__ void __launch_bounds__(THREADS, 4)
cpu_order_quantize_kernel(const float* x, uint8_t* blocks, float* scales, float* hx, int chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const float* xb = x + (size_t) c * 32;
    uint8_t* out = blocks + (size_t) c * 34;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    const float s = amax > 0.0f ? __fdiv_rn(amax, 127.0f) : 0.0f;
    const float inv = s > 0.0f ? __fdiv_rn(1.0f, s) : 0.0f;
    scales[c] = s;
    const uint16_t bits = __half_as_ushort(__float2half_rn(s));
    out[0] = (uint8_t) bits;
    out[1] = (uint8_t) (bits >> 8);
    int sum = 0;
    for (int j = 0; j < 32; ++j) {
        const float t = __fmul_rn(xb[j], inv);
        int v = (int) __fadd_rn(t, t >= 0.0f ? 0.5f : -0.5f);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        out[2 + j] = (uint8_t) (int8_t) v;
        sum += v;
    }
    hx[c] = __fmul_rn(s, (float) sum);
}

// Plan v0.3 P4 token graph: one Wave32; k <= 32.
__global__ void __launch_bounds__(32, 4)
hit_select_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row, int k,
                  int n_expert, int32_t* __restrict__ slot, int32_t* __restrict__ dst,
                  int32_t* __restrict__ count) {
    const int lane = threadIdx.x;
    int s = -1;
    if (lane < k) {
        const int e = ids[lane];
        if (e >= 0 && e < n_expert) s = res_row[e];
    }
#if defined(__HIP_PLATFORM_AMD__)
    // This block launches exactly 32 threads; only the low half can be active even on Wave64.
    const unsigned hit = static_cast<unsigned>(__ballot(s >= 0));
#else
    const unsigned hit = (unsigned) __ballot_sync(kWarpFullMask, s >= 0);
#endif
    if (s >= 0) {
        const int at = __popc(hit & ((1u << lane) - 1u));
        slot[at] = s;
        dst[at] = lane;
    }
    if (lane == 0) *count = __popc(hit);
}

// Plan v0.3 P6: up to 128 routed entries; four Wave32s, ballots compacted in entry order.
static_assert(4u * sizeof(int) <= kGfx1101MaxLdsBytes,
              "hit_select_multi_kernel LDS exceeds gfx1101 65536 B/CU budget");
__global__ void __launch_bounds__(128, 4)
hit_select_multi_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row, int n,
                        int n_expert, int32_t* __restrict__ slot, int32_t* __restrict__ dst,
                        int32_t* __restrict__ count) {
    __shared__ __align__(16) int warp_count[4];
    const int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    int s = -1;
    if (i < n) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) s = res_row[e];
    }
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    const unsigned hit = (unsigned) __ballot(s >= 0);
#elif defined(__HIP_PLATFORM_AMD__)
    const unsigned long long hit64 = static_cast<unsigned long long>(__ballot(s >= 0));
    const unsigned hit = static_cast<unsigned>((warp & 1) ? (hit64 >> 32) : (hit64 & 0xffffffffull));
#else
    const unsigned hit = (unsigned) __ballot_sync(kWarpFullMask, s >= 0);
#endif
    if (lane == 0) warp_count[warp] = __popc(hit);
    s2_sync_lds();
    int before = 0;
    for (int w = 0; w < warp; ++w) before += warp_count[w];
    if (s >= 0) {
        const int at = before + __popc(hit & ((1u << lane) - 1u));
        slot[at] = s;
        dst[at] = i;
    }
    if (i == 0) *count = warp_count[0] + warp_count[1] + warp_count[2] + warp_count[3];
}

__global__ void __launch_bounds__(THREADS, 4)
add_hits_kernel(float* __restrict__ parts, const float* __restrict__ hit_out,
                const int32_t* __restrict__ dst, const int32_t* __restrict__ count, int n_embd) {
    const int h = blockIdx.y;
    if (h >= *count) return;
    const size_t row = (size_t) dst[h] * (size_t) n_embd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x)
        parts[row + i] += hit_out[row + i];
}

__global__ void __launch_bounds__(THREADS, 4)
add_hits_vec4_kernel(float4* __restrict__ parts4, const float4* __restrict__ hit_out4,
                     const int32_t* __restrict__ dst, const int32_t* __restrict__ count, int n4) {
    const int h = blockIdx.y;
    if (h >= *count) return;
    const size_t row4 = (size_t) dst[h] * (size_t) n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 p = parts4[row4 + i];
        const float4 a = hit_out4[row4 + i];
        p.x += a.x;
        p.y += a.y;
        p.z += a.z;
        p.w += a.w;
        parts4[row4 + i] = p;
    }
}

static_assert(sizeof(int) * GMAX * 8u * (H / 32u) + sizeof(float) * GMAX * (H / 32u) <= kGfx1101MaxLdsBytes,
              "gu_grouped_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * GMAX * 8u * (FF / 32u) + sizeof(float) * GMAX * (FF / 32u) <= kGfx1101MaxLdsBytes,
              "down_grouped_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * 8u * GMAX * (H / 32u) + sizeof(int2) * GMAX * (H / 32u) <= kGfx1101MaxLdsBytes,
              "gu_grouped_t_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * 8u * GMAX * (FF / 32u) + sizeof(int2) * GMAX * (FF / 32u) <= kGfx1101MaxLdsBytes,
              "down_grouped_t_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * (128u * 4u + 129u) <= kGfx1101MaxLdsBytes,
              "group_resident_kernel LDS exceeds gfx1101 65536 B/CU budget");

__device__ __forceinline__ float chunk_dot_soa(uint2 cb, const int* xw_base, int nc, int c, float dw, float dx) {
    const uint8_t* cbytes = (const uint8_t*) &cb;
    int s = 0, hx = 0;
    const int ones = 0x01010101;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int cw = expand_byte_codes(cbytes[j]);
        const int xw = xw_base[j * nc + c];
        s = s2_dp4a(cw, xw, s);
        hx = s2_dp4a(ones, xw, hx);
    }
    return dw * dx * (float) (s - hx);
}

template <int SKIP>
__global__ void __launch_bounds__(THREADS, 2)
gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                  const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales,
                  float* __restrict__ gate_up, int cap_entries) {
    // SoA [GMAX][8][H / 32]: eliminates 8-way LDS bank conflicts on stride-8 int loads/stores.
    __shared__ __align__(16) int xs_q[GMAX][8][H / 32];
    __shared__ __align__(16) float xs_d[GMAX][H / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (H / 32); i += blockDim.x) {
        const int k = i / (H / 32), c = i - k * (H / 32);
        const uint8_t* xb = x_q8_0 + (size_t) ent_tok[e0 + k] * (size_t) (H / 32) * 34 + (size_t) c * 34;
        xs_d[k][c] = x_scales ? x_scales[(size_t) ent_tok[e0 + k] * (H / 32) + c] : f16_at(xb);
        stage_q8_words_soa(xb, &xs_q[k][0][0], H / 32, c);
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    for (int rr = warp; rr < GU_ROWS; rr += 8) {
        const int i = row0 + rr;
        const uint8_t* codes = blob + (size_t) i * ROW_GU;
        const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
        uint2 cb[GU_CHUNKS];
        float dw[GU_CHUNKS];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS; ++q) {
            const int c = lane + 32 * q;
            if (c < H / 32) {
                cb[q] = *(const uint2*) (codes + (size_t) c * 8);
                dw[q] = f16_at(scales + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c >= H / 32) break;
                acc += chunk_dot_soa(cb[q], &xs_q[k][0][0], H / 32, c, dw[q], xs_d[k][c]);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                const size_t base = (i & 1) ? ((size_t) cap_entries * FF + (size_t) e * FF) : ((size_t) e * FF);
                gate_up[base + (size_t) r] = sum;
            }
        }
    }
}

template <int SKIP>
__global__ void __launch_bounds__(THREADS, 2)
down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                    const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                    float* __restrict__ out) {
    // SoA [GMAX][8][FF / 32]: eliminates LDS bank conflicts on stride-8 int reads in the hot loop.
    __shared__ __align__(16) int hs_q[GMAX][8][FF / 32];
    __shared__ __align__(16) float hs_d[GMAX][FF / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (FF / 32); i += blockDim.x) {
        const int k = i / (FF / 32), c = i - k * (FF / 32);
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) (FF / 32) * 34 + (size_t) c * 34;
        hs_d[k][c] = h_scales ? h_scales[(size_t) (e0 + k) * (FF / 32) + c] : f16_at(xb);
        stage_q8_words_soa(xb, &hs_q[k][0][0], FF / 32, c);
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int rr = warp; rr < D_ROWS; rr += 8) {
        const int r = row0 + rr;
        const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        const int c = lane;
        uint2 cb = make_uint2(0, 0);
        float dw = 0.0f;
        if (c < FF / 32) {
            cb = *(const uint2*) (codes + (size_t) c * 8);
            dw = f16_at(scales + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
            if (c < FF / 32) acc += chunk_dot_soa(cb, &hs_q[k][0][0], FF / 32, c, dw, hs_d[k][c]);
            const float sum = warp_sum(acc);
            if (lane == 0) out[(size_t) ent_dst[e0 + k] * H + r] = sum;
        }
    }
}

// Stages chunk `i = k * NC + c` of a group: its regrouped words at `xs_w[j * STRIDE + i]` and (dx, hx) at `xs_dh[i]`.
template <int STRIDE>
__device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i) {
    int X[8];
    const int hx = load_x_chunk(xb, X);
#pragma unroll
    for (int j = 0; j < 8; ++j) xs_w[j * STRIDE + i] = X[j];
    xs_dh[i] = make_int2(__float_as_int(dx), hx);
}

__device__ __forceinline__ void accum_staged_pair(const int* __restrict__ xs_w, const int2* __restrict__ xs_dh,
                                                  int stride, int at, const int m0[8], const int m1[8],
                                                  float dw0, float dw1, float& acc0, float& acc1) {
    int X[8];
    load_staged_x(xs_w, stride, at, X);
    const int2 dh = xs_dh[at];
    const float dx = __int_as_float(dh.x);
    acc0 = fmaf(dw0 * dx, (float) (chunk_s(m0, X) - dh.y), acc0);
    acc1 = fmaf(dw1 * dx, (float) (chunk_s(m1, X) - dh.y), acc1);
}

// Compact packed-weight accumulation: expands uint2 codes on the fly to save 24..36 VGPRs (stays <= 96 VGPR).
__device__ __forceinline__ void accum_staged_pair_packed(const int* __restrict__ xs_w, const int2* __restrict__ xs_dh,
                                                         int stride, int at, uint2 cb0, uint2 cb1,
                                                         float dw0, float dw1, float& acc0, float& acc1) {
    int X[8], m[8];
    load_staged_x(xs_w, stride, at, X);
    const int2 dh = xs_dh[at];
    const float dx = __int_as_float(dh.x);
    expand_codes(cb0, m);
    acc0 = fmaf(dw0 * dx, (float) (chunk_s(m, X) - dh.y), acc0);
    expand_codes(cb1, m);
    acc1 = fmaf(dw1 * dx, (float) (chunk_s(m, X) - dh.y), acc1);
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS, 2)
gu_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                    const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales,
                    float* __restrict__ gate_up, int cap_entries) {
    constexpr int NC = H / 32;
    __shared__ __align__(16) int xs_w[8 * MAX_E * NC];
    __shared__ __align__(16) int2 xs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const int tok = ent_tok[e0 + k];
                const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = x_scales ? x_scales[(size_t) tok * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, xs_w, xs_dh, t);
            }
            s2_sync_lds();
#pragma unroll 1
            for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
                const int i = row0 + 2 * pp;
                const uint8_t* codes = blob + (size_t) i * ROW_GU;
                const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c < NC) {
                        int m0[8], m1[8];
                        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                        expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1);
                        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                        const float dw1 = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                        accum_staged_pair(xs_w, xs_dh, NC, c, m0, m1, dw0, dw1, acc0, acc1);
                    }
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const int tok = ent_tok[e0 + k];
            const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = x_scales ? x_scales[(size_t) tok * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, xs_w, xs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
            const int i = row0 + 2 * pp;
            const uint8_t* codes = blob + (size_t) i * ROW_GU;
            const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
            int m0[GU_CHUNKS][8], m1[GU_CHUNKS][8];
            float dw0[GU_CHUNKS], dw1[GU_CHUNKS];
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c < NC) {
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0[q]);
                    expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1[q]);
                    dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                    dw1[q] = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                }
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c >= NC) break;
                    accum_staged_pair(xs_w, xs_dh, MAX_E * NC, k * NC + c, m0[q], m1[q], dw0[q], dw1[q], acc0, acc1);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    }
}

// Lane 15 RDNA3 VGPR-bounded grouped gate+up kernel (<= 72 VGPR -> 16 waves/SIMD, adaptive MAX_E LDS tiling).
template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS, (MAX_E <= 4 ? 4 : 2))
gu_grouped_t_packed_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                           const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales,
                           float* __restrict__ gate_up, int cap_entries) {
    constexpr int NC = H / 32;
    __shared__ __align__(16) int xs_w[8 * MAX_E * NC];
    __shared__ __align__(16) int2 xs_dh[MAX_E * NC];
    static_assert(sizeof(xs_w) + sizeof(xs_dh) <= kGfx1101MaxLdsBytes,
                  "gu_grouped_t_packed_kernel LDS exceeds gfx1101 65536 B/CU budget");
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;

    for (int k0 = 0; k0 < ne; k0 += MAX_E) {
        if (k0 > 0) s2_sync_lds();
        const int ntile = min(MAX_E, ne - k0);
        for (int i = t; i < ntile * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const int tok = ent_tok[e0 + k0 + k];
            const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = x_scales ? x_scales[(size_t) tok * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, xs_w, xs_dh, i);
        }
        s2_sync_lds();
#pragma unroll 1
        for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
            const int i = row0 + 2 * pp;
            const uint8_t* codes = blob + (size_t) i * ROW_GU;
            const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
            uint2 cb0[GU_CHUNKS], cb1[GU_CHUNKS];
            float dw0[GU_CHUNKS], dw1[GU_CHUNKS];
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c < NC) {
                    cb0[q] = *(const uint2*) (codes + (size_t) c * 8);
                    cb1[q] = *(const uint2*) (codes + ROW_GU + (size_t) c * 8);
                    dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                    dw1[q] = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                }
            }
            for (int k = 0; k < ntile; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c >= NC) break;
                    accum_staged_pair_packed(xs_w, xs_dh, MAX_E * NC, k * NC + c, cb0[q], cb1[q], dw0[q], dw1[q], acc0, acc1);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    }
}

// Lane 15 RDNA3 half-Wave32 grouped down projection for FF/32 <= 16 (q4_lite FF=512 -> 100% lane utilization).
template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS, 4)
down_grouped_t_half_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                           const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                           const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                           float* __restrict__ out) {
    constexpr int NC = FF / 32;
    static_assert(NC <= 16, "down_grouped_t_half_kernel requires FF/32 <= 16");
    __shared__ __align__(16) int hs_w[8 * MAX_E * NC];
    __shared__ __align__(16) int2 hs_dh[MAX_E * NC];
    static_assert(sizeof(hs_w) + sizeof(hs_dh) <= kGfx1101MaxLdsBytes,
                  "down_grouped_t_half_kernel LDS exceeds gfx1101 65536 B/CU budget");
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int half = lane >> 4, c = lane & 15;
    const int hw = warp * 2 + half;  // 16 half-waves per 256-thread CTA -> 32 rows per loop step!
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;

    for (int k0 = 0; k0 < ne; k0 += MAX_E) {
        if (k0 > 0) s2_sync_lds();
        const int ntile = min(MAX_E, ne - k0);
        for (int i = t; i < ntile * NC; i += blockDim.x) {
            const int k = i / NC, cc = i - k * NC;
            const uint8_t* xb = h_q8_0 + (size_t) (e0 + k0 + k) * (size_t) NC * 34 + (size_t) cc * 34;
            const float dx = h_scales ? h_scales[(size_t) (e0 + k0 + k) * NC + cc] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, hs_w, hs_dh, i);
        }
        s2_sync_lds();
#pragma unroll 1
        for (int pp = hw; pp < D_ROWS / 2; pp += 16) {
            const int r = row0 + 2 * pp;
            const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
            const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
            uint2 cb0 = make_uint2(0, 0), cb1 = make_uint2(0, 0);
            float dw0 = 0.0f, dw1 = 0.0f;
            if (c < NC) {
                cb0 = *(const uint2*) (codes + (size_t) c * 8);
                cb1 = *(const uint2*) (codes + ROW_D + (size_t) c * 8);
                dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
            }
            for (int k = 0; k < ntile; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    accum_staged_pair_packed(hs_w, hs_dh, MAX_E * NC, k * NC + c, cb0, cb1, dw0, dw1, acc0, acc1);
                }
                const float s0 = warp_sum_16(acc0);
                const float s1 = warp_sum_16(acc1);
                if (c == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    }
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS, 2)
down_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                      const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                      float* __restrict__ out) {
    constexpr int NC = FF / 32;
    __shared__ __align__(16) int hs_w[8 * MAX_E * NC];
    __shared__ __align__(16) int2 hs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, hs_w, hs_dh, t);
            }
            s2_sync_lds();
            for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
                const int r = row0 + 2 * pp;
                const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
                const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
                const int c = lane;
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    int m0[8], m1[8];
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                    expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                    const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                    const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
                    accum_staged_pair(hs_w, hs_dh, NC, c, m0, m1, dw0, dw1, acc0, acc1);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, hs_w, hs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
            const int r = row0 + 2 * pp;
            const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
            const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
            const int c = lane;
            int m0[8], m1[8];
            float dw0 = 0.0f, dw1 = 0.0f;
            if (c < NC) {
                expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    accum_staged_pair(hs_w, hs_dh, MAX_E * NC, k * NC + c, m0, m1, dw0, dw1, acc0, acc1);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    }
}

// Plan v0.3 P6: groups built on the device when every expert is resident at `base + id * blob` (the MTP layer).
__global__ void __launch_bounds__(128, 4)
group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                      long long blob, unsigned long long* __restrict__ grp_ptr,
                      int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                      int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int e_s[128], first_s[128], size_s[128], gidx_s[128], gstart_s[129];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    s2_sync_lds();
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    s2_sync_lds();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    s2_sync_lds();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}
