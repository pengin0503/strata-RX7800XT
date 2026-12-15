#pragma once
// src/kernels/cuda/qsa_decode_attn_kernels.cuh
// Split from engine/src/kernels/cuda/qsa_decode_attn.cu for RDNA3 (gfx1101, Wave32) optimization
// and <= 52 KB file modularity. Included inside `namespace strata::kernels { namespace { ... } }`.
//
// Wave32 DPP (gfx1101 / RX 7800 XT, ROCm 10.2): in-register v_permlanex16_b32 + DPP row_xmask:M
// (and ds_swizzle bitmode XOR on other AMD Wave32 targets) under
// `#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32`,
// with bit-exact `__shfl_xor_sync` fallback for CUDA and Wave64 (gfx906).

// Safe online-softmax exp helper: bit-exact __expf for finite diffs, NaN/Inf-safe otherwise.
__device__ __forceinline__ float safe_expf_fast(float diff) {
    return isfinite(diff) ? __expf(diff) : (diff > 0.0f ? FLT_MAX : 0.0f);
}


// Wave32 butterfly lane exchange (M = 1, 2, 4, 8, 16), bit-exact with __shfl_xor_sync.
// On AMD Wave32: uses v_permlanex16_b32 for M == 16 and in-register DPP row_xmask:M on RDNA3/4
// (gfx11/gfx12) or ds_swizzle bitmode XOR on other Wave32 targets; keeps __shfl_xor_sync on CUDA/Wave64.
template <int M> __device__ __forceinline__ float shfl_wave32_xor(float v) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8 || M == 16, "invalid butterfly XOR mask");
    return strata::core::wave32_shfl_xor_f32<M>(v);
}

template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
    (void) DPP;
    return shfl_wave32_xor<M>(v);
}
template <bool DPP = false> __device__ __forceinline__ float warp_sum_x(float v) {
    (void) DPP;
    return strata::core::wave32_reduce_sum_f32(v);
}
template <bool DPP = false> __device__ __forceinline__ float warp_max_x(float v) {
    (void) DPP;
    return strata::core::wave32_reduce_max_f32(v);
}
__device__ __forceinline__ float warp_sum(float v) { return strata::core::wave32_reduce_sum_f32(v); }
__device__ __forceinline__ float warp_max(float v) { return strata::core::wave32_reduce_max_f32(v); }

// STRATA_QSA_DECODE_PERMLANE used to compile two identical butterflies:
// shfl_x already performs the Wave32 cross-half permutation at M=16.
// Keep a single specialization and the same CUDA/Wave64 fallbacks.
// 12-head reduce-scatter with warp_sum's exact butterfly pairing order (16 shuffles instead of 60).
template <bool DPP = false> __device__ __forceinline__ float reduce12(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + shfl_x<DPP, 16>(hi ? part[i] : part[i + 8]);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE, bool NT_KV = false>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.v_pool + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        const float sc = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.v_scale + row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP)));
        return (float) kv_load_i8<NT_KV>(p.v_q + row * HD + d) * sc;
    } else if constexpr (KV_MODE == 4) {   // K8+TQ4(V): 4-bit Gaussian Lloyd-Max V unpacked via v_perm_b32
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(&blk->d))) * (1.0f / octave_gfx1101::kLutOne);
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = kv_load_u8<NT_KV>(blk->qs + j);
        const uint32_t code = (rem < 16) ? (byte & 0x0Fu) : (byte >> 4);
        const int8_t q = static_cast<int8_t>(octave_gfx1101::unpack_lut4_4x(code) & 0xFFu);
        return (float) q * dd;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(&blk->d)));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = kv_load_u8<NT_KV>(blk->qs + j);
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

// 4-cell batched TQ4 V unpack via a single unpack_lut4_4x (2 v_perm_b32 on RDNA3), bit-identical to 4x load_v1<4>.

// 8 consecutive values of one cell's key or value row for KV head `kvh`, dimensions [d0, d0+8).
// Per-format bodies; `load8` below is the KV_MODE dispatcher. value=false is the K side, true the V side.
template <bool NT_KV = false>
__device__ __forceinline__ void load8_f16(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const uint16_t* base = (value ? p.v_pool : p.k_pool) + row * HD + d0;
    const uint4 raw = kv_load_u4<NT_KV>(reinterpret_cast<const uint4*>(base));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}
template <bool NT_KV = false>
__device__ __forceinline__ void load8_q8_prescaled(const int8_t* base_codes, int d0, float sc, float* out) {
    const uint2 raw = kv_load_u2<NT_KV>(reinterpret_cast<const uint2*>(base_codes + d0));
    const int8_t* c = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int j = 0; j < 8; ++j) out[j] = (float) c[j] * sc;
}
template <bool NT_KV = false>
__device__ __forceinline__ void load8_q8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    const int8_t* codes = (value ? p.v_q : p.k_q) + row * HD;
    const uint16_t sbits = kv_load_u16<NT_KV>((value ? p.v_scale : p.k_scale) + row * (HD / KV_Q8_GROUP) + d0 / KV_Q8_GROUP);
    const float sc = __half2float(__ushort_as_half(sbits));
    load8_q8_prescaled<NT_KV>(codes, d0, sc, out);
}
template <bool NT_KV = false>
__device__ __forceinline__ void load8_q4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(&blk->d)));
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    // block_q4_0 is 18 bytes (2-byte aligned); 4 x uint16_t loads halve memory ops safely.
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(blk->qs + j);
    uint16_t w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = kv_load_u16<NT_KV>(pairs + k);
    if (rem < 16) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[2 * k + 0] = (float) ((int) (w[k] & 0x0Fu) - 8) * d;
            out[2 * k + 1] = (float) ((int) ((w[k] >> 8) & 0x0Fu) - 8) * d;
        }
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out[2 * k + 0] = (float) ((int) ((w[k] >> 4) & 0x0Fu) - 8) * d;
            out[2 * k + 1] = (float) ((int) ((w[k] >> 12) & 0x0Fu) - 8) * d;
        }
    }
}
template <bool NT_KV = false>
__device__ __forceinline__ void load8_tq4(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((value ? p.v_q4 : p.k_q4) + row * bytes_per_head) + b;
    const float d = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(&blk->d))) * (1.0f / octave_gfx1101::kLutOne);
    const int j = (rem == 0 || rem == 16) ? 0 : 8;
    const uint16_t* pairs = reinterpret_cast<const uint16_t*>(blk->qs + j);
    const uint16_t w0 = kv_load_u16<NT_KV>(pairs + 0);
    const uint16_t w1 = kv_load_u16<NT_KV>(pairs + 1);
    const uint16_t w2 = kv_load_u16<NT_KV>(pairs + 2);
    const uint16_t w3 = kv_load_u16<NT_KV>(pairs + 3);
    const int shift = (rem < 16) ? 0 : 4;
    const uint32_t p0 = ((uint32_t) (((w0 & 0xFFu) >> shift) & 0x0Fu))
                      | ((uint32_t) (((w0 >> (8 + shift)) & 0x0Fu)) << 8)
                      | ((uint32_t) (((w1 & 0xFFu) >> shift) & 0x0Fu) << 16)
                      | ((uint32_t) (((w1 >> (8 + shift)) & 0x0Fu)) << 24);
    const uint32_t p1 = ((uint32_t) (((w2 & 0xFFu) >> shift) & 0x0Fu))
                      | ((uint32_t) (((w2 >> (8 + shift)) & 0x0Fu)) << 8)
                      | ((uint32_t) (((w3 & 0xFFu) >> shift) & 0x0Fu) << 16)
                      | ((uint32_t) (((w3 >> (8 + shift)) & 0x0Fu)) << 24);
    const uint32_t u0 = octave_gfx1101::unpack_lut4_4x(p0);
    const uint32_t u1 = octave_gfx1101::unpack_lut4_4x(p1);
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k] = (float) static_cast<int8_t>((u0 >> (8 * k)) & 0xFFu) * d;
#pragma unroll
    for (int k = 0; k < 4; ++k) out[k + 4] = (float) static_cast<int8_t>((u1 >> (8 * k)) & 0xFFu) * d;
}
template <int KV_MODE, bool NT_KV = false>
__device__ __forceinline__ void load8(const QsaAttnPools& p, bool value, long long row, int d0, float* out) {
    if constexpr (KV_MODE == 0) load8_f16<NT_KV>(p, value, row, d0, out);
    else if constexpr (KV_MODE == 1) load8_q8<NT_KV>(p, value, row, d0, out);
    else if constexpr (KV_MODE == 3) {
        // hybrid K8V4: both sides are defined - K unrotated INT8, V rotated Q4_0 - so a value=true call
        // reads the Q4_0 pool instead of dereferencing the null v_q (no call site does today; PR review)
        if (value) load8_q4<NT_KV>(p, value, row, d0, out);
        else load8_q8<NT_KV>(p, value, row, d0, out);
    } else if constexpr (KV_MODE == 4) {
        // hybrid K8+TQ4(V): K unrotated INT8, V rotated 4-bit Gaussian Lloyd-Max unpacked via v_perm_b32
        if (value) load8_tq4<NT_KV>(p, value, row, d0, out);
        else load8_q8<NT_KV>(p, value, row, d0, out);
    } else load8_q4<NT_KV>(p, value, row, d0, out);
}

// One cell's G probabilities (G/4 broadcast float4 loads) into the G accumulators: every accumulator takes one fmaf,
// so the sums are the per-head loop's, bit for bit, for any G.
template <int GG> __device__ __forceinline__ void fold_cell(float (&acc)[GG], const float* w, float v) {
    const float4* w4 = reinterpret_cast<const float4*>(w);
    if constexpr (GG == 12) {   // Flash-Next: the expressions this replaced, so its device code is unchanged
        const float4 w0 = w4[0], w1 = w4[1], w2 = w4[2];
        acc[0] = fmaf(w0.x, v, acc[0]);  acc[1] = fmaf(w0.y, v, acc[1]);
        acc[2] = fmaf(w0.z, v, acc[2]);  acc[3] = fmaf(w0.w, v, acc[3]);
        acc[4] = fmaf(w1.x, v, acc[4]);  acc[5] = fmaf(w1.y, v, acc[5]);
        acc[6] = fmaf(w1.z, v, acc[6]);  acc[7] = fmaf(w1.w, v, acc[7]);
        acc[8] = fmaf(w2.x, v, acc[8]);  acc[9] = fmaf(w2.y, v, acc[9]);
        acc[10] = fmaf(w2.z, v, acc[10]); acc[11] = fmaf(w2.w, v, acc[11]);
        return;
    }
#pragma unroll
    for (int i = 0; i < GG / 4; ++i) {
        const float4 x = w4[i];
        acc[4 * i + 0] = fmaf(x.x, v, acc[4 * i + 0]);
        acc[4 * i + 1] = fmaf(x.y, v, acc[4 * i + 1]);
        acc[4 * i + 2] = fmaf(x.z, v, acc[4 * i + 2]);
        acc[4 * i + 3] = fmaf(x.w, v, acc[4 * i + 3]);
    }
}

// the q8_v3 kernel's value loop: Flash-Next (12 heads per KV head) keeps the expressions this kernel always had (its device code is
// unchanged); any other G folds the cell with fold_cell.  A template, so the branch not taken is not instantiated (G is not 12 in a
// non-Flash-Next build, and the 12-element initialiser below would not compile).
template <int GG> __device__ __forceinline__ void fold_cell_v3(float (&acc)[GG], const float* w, float v) {
    if constexpr (GG == 12) {
        const float4 p0 = *reinterpret_cast<const float4*>(&w[0]);
        const float4 p1 = *reinterpret_cast<const float4*>(&w[4]);
        const float4 p2 = *reinterpret_cast<const float4*>(&w[8]);
        const float pr[GG] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w, p2.x, p2.y, p2.z, p2.w};
#pragma unroll
        for (int h = 0; h < GG; ++h) acc[h] = fmaf(pr[h], v, acc[h]);
    } else {
        fold_cell<GG>(acc, w, v);
    }
}


template <int KV_MODE, bool NT_KV = false>
__device__ __forceinline__ float load_v1_prescaled(const QsaAttnPools& p, long long row, int d, float sc) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.v_pool + row * HD + d)));
    } else if constexpr (KV_MODE == 1) {
        return (float) kv_load_i8<NT_KV>(p.v_q + row * HD + d) * sc;
    } else if constexpr (KV_MODE == 4) {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = kv_load_u8<NT_KV>(blk->qs + j);
        const uint32_t code = (rem < 16) ? (byte & 0x0Fu) : (byte >> 4);
        const int8_t q = static_cast<int8_t>(octave_gfx1101::unpack_lut4_4x(code) & 0xFFu);
        return (float) q * sc;
    } else {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = kv_load_u8<NT_KV>(blk->qs + j);
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * sc;
    }
}

template <int KV_MODE, bool NT_KV = false>
__device__ __forceinline__ void load_v4_prescaled(const QsaAttnPools& p, long long r0, long long r1, long long r2,
                                                  long long r3, int d, float4 ds,
                                                  float& v0, float& v1, float& v2, float& v3) {
    if constexpr (KV_MODE == 4) {
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const int j = rem < 16 ? rem : (rem - 16);
        const block_q4_0* b0 = reinterpret_cast<const block_q4_0*>(p.v_q4 + r0 * bytes_per_head) + b;
        const block_q4_0* b1 = reinterpret_cast<const block_q4_0*>(p.v_q4 + r1 * bytes_per_head) + b;
        const block_q4_0* b2 = reinterpret_cast<const block_q4_0*>(p.v_q4 + r2 * bytes_per_head) + b;
        const block_q4_0* b3 = reinterpret_cast<const block_q4_0*>(p.v_q4 + r3 * bytes_per_head) + b;
        const uint8_t q0 = kv_load_u8<NT_KV>(b0->qs + j);
        const uint8_t q1 = kv_load_u8<NT_KV>(b1->qs + j);
        const uint8_t q2 = kv_load_u8<NT_KV>(b2->qs + j);
        const uint8_t q3 = kv_load_u8<NT_KV>(b3->qs + j);
        const uint32_t c0 = (rem < 16) ? (q0 & 0x0Fu) : (q0 >> 4);
        const uint32_t c1 = (rem < 16) ? (q1 & 0x0Fu) : (q1 >> 4);
        const uint32_t c2 = (rem < 16) ? (q2 & 0x0Fu) : (q2 >> 4);
        const uint32_t c3 = (rem < 16) ? (q3 & 0x0Fu) : (q3 >> 4);
        const uint32_t packed = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
        const uint32_t vals = octave_gfx1101::unpack_lut4_4x(packed);
        v0 = (float) static_cast<int8_t>(vals & 0xFFu) * ds.x;
        v1 = (float) static_cast<int8_t>((vals >> 8) & 0xFFu) * ds.y;
        v2 = (float) static_cast<int8_t>((vals >> 16) & 0xFFu) * ds.z;
        v3 = (float) static_cast<int8_t>((vals >> 24) & 0xFFu) * ds.w;
    } else if constexpr (KV_MODE == 1) {
        // Issue all 4 INT8 V loads together (coalesced 32B/wave across d=t) before dequant multiply.
        const int8_t q0 = kv_load_i8<NT_KV>(p.v_q + r0 * HD + d);
        const int8_t q1 = kv_load_i8<NT_KV>(p.v_q + r1 * HD + d);
        const int8_t q2 = kv_load_i8<NT_KV>(p.v_q + r2 * HD + d);
        const int8_t q3 = kv_load_i8<NT_KV>(p.v_q + r3 * HD + d);
        v0 = (float) q0 * ds.x;
        v1 = (float) q1 * ds.y;
        v2 = (float) q2 * ds.z;
        v3 = (float) q3 * ds.w;
    } else {
        v0 = load_v1_prescaled<KV_MODE, NT_KV>(p, r0, d, ds.x);
        v1 = load_v1_prescaled<KV_MODE, NT_KV>(p, r1, d, ds.y);
        v2 = load_v1_prescaled<KV_MODE, NT_KV>(p, r2, d, ds.z);
        v3 = load_v1_prescaled<KV_MODE, NT_KV>(p, r3, d, ds.w);
    }
}

template <int KV_MODE, bool NT_KV = false>
__device__ __forceinline__ void stage_v_scales_lds(const QsaAttnPools& p, const long long* srow, int n_here,
                                                   int t, float (*sv_scale)[CHUNK]) {
    if constexpr (KV_MODE == 1) {
        const int sc_c = t >> 2, sc_g = t & 3;
        const long long sc_r = (sc_c < n_here) ? srow[sc_c] : -1LL;
        sv_scale[sc_g][sc_c] = (sc_r >= 0)
            ? __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.v_scale + sc_r * (HD / KV_Q8_GROUP) + sc_g)))
            : 0.0f;
    } else if constexpr (KV_MODE >= 2) {
        constexpr int kBytesPerHead = (HD / QK4_0) * sizeof(block_q4_0);
        const int sc_b = t & 7;
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const int sc_c = (t >> 3) + k * 32;
            const long long sc_r = (sc_c < n_here) ? srow[sc_c] : -1LL;
            float d = 0.0f;
            if (sc_r >= 0) {
                const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + sc_r * kBytesPerHead) + sc_b;
                d = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(&blk->d)));
                if constexpr (KV_MODE == 4) d *= (1.0f / octave_gfx1101::kLutOne);
            }
            sv_scale[sc_b][sc_c] = d;
        }
    }
}


__device__ __forceinline__ float dot8_q4(const float (&k8)[8], float4 qa, float4 qb) {
    return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
           k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
}

template <bool SWIZZLE>
__device__ __forceinline__ void stage_q_and_srow(const float* __restrict__ q, const QsaAttnPools& p,
                                                 const int32_t* __restrict__ ids, int kvh, int n_kv_heads,
                                                 int page_size, int c0, int n_here, int t,
                                                 float (&sq)[G][HD], long long (&srow)[CHUNK]) {
    const float* q_kvh = q + (size_t) (kvh * G) * HD;
    if ((HD % 4 == 0) && ((reinterpret_cast<uintptr_t>(q_kvh) & 15u) == 0u)) {
        const float4* q4 = reinterpret_cast<const float4*>(q_kvh);
        constexpr int kHd4 = HD / 4;
        for (int i4 = t; i4 < G * kHd4; i4 += THREADS) {
            const int h = i4 / kHd4;
            const int d = (i4 - h * kHd4) * 4;
            const int sd = SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
            *reinterpret_cast<float4*>(&sq[h][sd]) = __ldg(q4 + i4);
        }
    } else {
        for (int i = t; i < G * HD; i += THREADS) {
            const int d = i % HD;
            const int sd = SWIZZLE ? (d ^ ((d >> 3) & 4)) : d;
            sq[i / HD][sd] = __ldg(q_kvh + i);
        }
    }
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids ? __ldg(ids + c0 + t) : (c0 + t);
            if (cell >= 0) {
                const bool ps4 = (page_size == 4);
                const int blk = ps4 ? (cell >> 2) : (cell / page_size);
                const int off = ps4 ? (cell & 3)  : (cell % page_size);
                const long long page = (long long) __ldg(p.page_table + blk);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + off;
            }
        }
        srow[t] = r;
    }
}

// The chunk kernel's body; `p` is the query's KV pools (the call's one set, or blockIdx.z's slot's set).
// (the body is a device function so the batch window's rows kernel below can run it over each query's own pools without
// the default kernel's signature, or the function-pointer types the pre-sm_75 / HIP selections build, changing)
template <int KV_MODE, bool LANE_CELL, bool QUERY_SWIZZLE, bool REDUCE12, bool NT_KV = false>
__device__ __forceinline__ void attn_chunk_body(const float* __restrict__ q, QsaAttnPools p,
                                                const int32_t* __restrict__ ids, const int32_t* __restrict__ step,
                                                int n_kv_heads, int page_size, float scale,
                                                float* __restrict__ part_acc, float* __restrict__ part_m,
                                                float* __restrict__ part_l, int n_chunks, int cap,
                                                long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    if (ids) ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads
    __shared__ __align__(16) float sp[G][CHUNK + 1];            // +1 stride eliminates 12-way LDS bank conflicts on score writes
    __shared__ __align__(16) long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    static_assert(sizeof(sq) + sizeof(sp) + sizeof(srow) <= kGfx1101MaxLdsBytes,
                  "qsa_decode_attn chunk LDS exceeds gfx1101 64 KB/CU");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    // Opt-in gfx906 batched attention: a bijective XOR of query dimensions in LDS only. It swaps the two
    // float4 halves of lanes whose bit 2 is set, retaining 16-byte alignment and the 12 KB tile.
    // The scoring reads undo this permutation; FP operands and operation order are unchanged.
    static_assert(!QUERY_SWIZZLE || !LANE_CELL, "query swizzle is for warp scoring only");
    // RDNA3 Wave32: bijective float4-half XOR eliminates 2-way ds_read_b128 LDS bank conflicts on sq[h][lane*8].
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    constexpr bool kSqSwizzle = !LANE_CELL;
#else
    constexpr bool kSqSwizzle = QUERY_SWIZZLE;
#endif
    stage_q_and_srow<kSqSwizzle>(q, p, ids, kvh, n_kv_heads, page_size, c0, n_here, t, sq, srow);
    STRATA_HIP_LDS_BARRIER();
    if constexpr (LANE_CELL) {
        // S25 (STRATA_ATTN_LANECELL=1): thread t scores cell t % 64 for heads 3 (t / 64) .. +2 by itself - the same
        // 8-dimension partial per former lane (the identical expression), then the former warp_sum's butterfly as
        // lane 0 ran it (a[l] += a[l + o] for o = 16 .. 1), so every score is bit-identical without 12 shuffle
        // reductions per cell
        constexpr int HPT = G * CHUNK / THREADS;   // heads per thread (3)
        const int c = t % CHUNK, h0 = (t / CHUNK) * HPT;
        if (c >= n_here || srow[c] < 0) {
#pragma unroll
            for (int j = 0; j < HPT; ++j) sp[h0 + j][c] = -FLT_MAX;
        } else {
            // Bit-exact 5-level online butterfly stack (15 VGPRs instead of a[HPT][32]=96 VGPRs, -81 VGPRs/thread):
            // Iterating m=0..31 in 5-bit-reversed order visits leaves in exact butterfly reduction order
            // (pairs (l, l+16), then (l, l+8), ..., (0, 1)) with identical left-to-right FP32 addition order.
            const long long row_c = srow[c];
            float k_sc[4];
            const int8_t* k_q_row = nullptr;
            if constexpr (KV_MODE == 1 || KV_MODE == 3 || KV_MODE == 4) {
                static_assert(HD / KV_Q8_GROUP == 4, "LANE_CELL hoisted Q8 k_scale assumes 4 groups per head");
                const uint2 raw_sc = kv_load_u2<NT_KV>(reinterpret_cast<const uint2*>(p.k_scale + row_c * (HD / KV_Q8_GROUP)));
                const uint16_t* sb = reinterpret_cast<const uint16_t*>(&raw_sc);
                k_sc[0] = __half2float(__ushort_as_half(sb[0]));
                k_sc[1] = __half2float(__ushort_as_half(sb[1]));
                k_sc[2] = __half2float(__ushort_as_half(sb[2]));
                k_sc[3] = __half2float(__ushort_as_half(sb[3]));
                k_q_row = p.k_q + row_c * HD;
            }
            float st[HPT][5];
#pragma unroll
            for (int m = 0; m < 32; ++m) {
                const int l = ((m & 1) << 4) | ((m & 2) << 2) | (m & 4) | ((m & 8) >> 2) | ((m & 16) >> 4);
                float k8[8];
                if constexpr (KV_MODE == 1 || KV_MODE == 3 || KV_MODE == 4) {
                    load8_q8_prescaled<NT_KV>(k_q_row, l * 8, k_sc[(l * 8) / KV_Q8_GROUP], k8);
                } else {
                    load8<KV_MODE, NT_KV>(p, false, row_c, l * 8, k8);
                }
#pragma unroll
                for (int j = 0; j < HPT; ++j) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h0 + j][l * 8 + 4]);
                    float v = dot8_q4(k8, qa, qb);
                    if ((m & 1) != 0) v = st[j][0] + v;
                    if ((m & 3) == 3) v = st[j][1] + v;
                    if ((m & 7) == 7) v = st[j][2] + v;
                    if ((m & 15) == 15) v = st[j][3] + v;
                    if (m == 31) {
                        sp[h0 + j][c] = (st[j][4] + v) * scale;
                    } else if ((m & 1) == 0) {
                        st[j][0] = v;
                    } else if ((m & 3) == 1) {
                        st[j][1] = v;
                    } else if ((m & 7) == 3) {
                        st[j][2] = v;
                    } else if ((m & 15) == 7) {
                        st[j][3] = v;
                    } else {
                        st[j][4] = v;
                    }
                }
            }
        }
    } else
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        if constexpr (REDUCE12) {
        float k8[8];
        load8<KV_MODE, NT_KV>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = kSqSwizzle ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            part[h] = dot8_q4(k8, qa, qb);
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12<false>(part, lane);
        const int head = head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) sp[head][c] = score * scale;
        } else {
        float k8[8];
        load8<KV_MODE, NT_KV>(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const int qflip = kSqSwizzle ? (lane & 4) : 0;
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
            const float s = warp_sum(dot8_q4(k8, qa, qb));
            if (lane == 0) sp[h][c] = s * scale;
        }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    // R28: Alias cell-major spt[CHUNK][G] and hoisted V-scales sv_scale into dead sq[G][HD] (zero extra LDS/barriers).
    constexpr int kVScGroups = (KV_MODE == 1) ? (HD / KV_Q8_GROUP) : ((KV_MODE >= 2) ? (HD / QK4_0) : 0);
    static_assert(CHUNK * G + kVScGroups * CHUNK <= G * HD, "spt + sv_scale exceeds dead sq LDS");
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    float (*const sv_scale)[CHUNK] = reinterpret_cast<float (*)[CHUNK]>(&sq[0][0] + CHUNK * G);
    if constexpr (KV_MODE >= 1) stage_v_scales_lds<KV_MODE, NT_KV>(p, srow, n_here, t, sv_scale);
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    const bool valid_a = (lane < n_here && srow[lane] >= 0);
    const bool valid_b = (lane + 32 < n_here && srow[lane + 32] >= 0);
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max(fmaxf(a, b));
        const float ea = valid_a ? safe_expf_fast(a - m) : 0.0f;
        const float eb = valid_b ? safe_expf_fast(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = isfinite(m) ? m : -FLT_MAX; part_l[slot * G + h] = isfinite(l) ? l : 0.0f; }
    }
    STRATA_HIP_LDS_BARRIER();
    // values: thread t owns dimension t for all G heads (4-cell batched V loads, broadcast float4 spt fold, prescaled V).
    const int vsc_idx = (KV_MODE == 1) ? (t / KV_Q8_GROUP) : (t / QK4_0);
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) {
            for (int k = 0; k < 4; ++k) {
                const long long rk = srow[c + k];
                if (rk < 0) continue;
                const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c + k] : 0.0f;
                const float vk = load_v1_prescaled<KV_MODE, NT_KV>(p, rk, t, sc);
                fold_cell<G>(acc, spt[c + k], vk);
            }
            continue;
        }
        const float4 ds = (KV_MODE >= 1) ? *reinterpret_cast<const float4*>(&sv_scale[vsc_idx][c]) : make_float4(0.f, 0.f, 0.f, 0.f);
        float v0, v1, v2, v3;
        load_v4_prescaled<KV_MODE, NT_KV>(p, r0, r1, r2, r3, t, ds, v0, v1, v2, v3);
        fold_cell<G>(acc, spt[c + 0], v0);
        fold_cell<G>(acc, spt[c + 1], v1);
        fold_cell<G>(acc, spt[c + 2], v2);
        fold_cell<G>(acc, spt[c + 3], v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c] : 0.0f;
        const float v = load_v1_prescaled<KV_MODE, NT_KV>(p, srow[c], t, sc);
        fold_cell<G>(acc, spt[c], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, bool LANE_CELL = false, bool QUERY_SWIZZLE = false, bool REDUCE12 = false, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                             const int32_t* __restrict__ ids,
                                                             const int32_t* __restrict__ step, int n_kv_heads,
                                                             int page_size, float scale, float* __restrict__ part_acc,
                                                             float* __restrict__ part_m, float* __restrict__ part_l,
                                                             int n_chunks, int cap = 0, long long scratch_stride = 0) {
    attn_chunk_body<KV_MODE, LANE_CELL, QUERY_SWIZZLE, REDUCE12, NT_KV>(q, p, ids, step, n_kv_heads, page_size,
                                                                                  scale, part_acc, part_m, part_l, n_chunks,
                                                                                  cap, scratch_stride);
}

// The same blocks for queries of different slots: query blockIdx.z reads its own slot's pools, everything else is
// attn_chunk_kernel's batched form (qsa_decode_attn_slots).
template <int KV_MODE, bool LANE_CELL, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_slots_kernel(const float* __restrict__ q, QsaAttnSlotPools ps,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks, int cap,
                                                                   long long scratch_stride) {
    attn_chunk_body<KV_MODE, LANE_CELL, false, false, NT_KV>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size,
                                                                       scale, part_acc, part_m, part_l, n_chunks, cap,
                                                                       scratch_stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_rows_kernel(const float* __restrict__ q, QsaAttnPoolsRows rows,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m,
                                                                  float* __restrict__ part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false, NT_KV>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size,
                                                                   scale, part_acc, part_m, part_l, n_chunks, cap,
                                                                   scratch_stride);
}

#if !defined(__HIPCC__)
// Turing (INT8 pools): attn_chunk_kernel<1> bit for bit, rearranged for the SM's shared-memory pipe, which the
// default kernel saturates (its time grew with the queries even with the SMs half empty).  Three changes, none to an
// operand or the order of an operation:
//   - the lane's slice of the 12 query heads (8 dimensions each) is read from shared memory once, into registers,
//     instead of two 16-byte reads per head per cell (with a two-way bank conflict at lane * 8);
//   - the 12 heads' lane sums are reduced with reduce12_gfx906 (16 shuffles, each sum warp_sum's pairs) instead of
//     12 warp_sums (60 shuffles);
//   - the probabilities are stored cell-major, so the value loop reads a cell's 12 as three 16-byte broadcasts.
// RTX 2080 Ti, 2051 selected cells: 1 / 2 / 3 / 4 queries 51.6 / 78.5 / 110 / 146 -> 34.5 / 41.0 / 73.0 / 84.9 us
// (with the merge); 600 cells 45.9 / 74.6 / 105 / 137 -> 28.6 / 32.8 / 33.5 / 33.3 us.  STRATA_ATTN_V3=0 keeps the
// default kernel; =1 takes this one on any CUDA card.
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_q8_v3_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale, float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m, float* __restrict__ part_l,
                                                                   int n_chunks, int cap = 0, long long scratch_stride = 0) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    if (ids) ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ __align__(16) float spt[CHUNK][G];   // cell-major: one cell's 12 heads are 3 float4
    __shared__ __align__(16) long long srow[CHUNK];
    static_assert(sizeof(sq) + sizeof(spt) + sizeof(srow) <= kGfx1101MaxLdsBytes,
                  "attn_chunk_q8_v3_kernel LDS exceeds gfx1101 64 KB/CU");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    stage_q_and_srow<true>(q, p, ids, kvh, n_kv_heads, page_size, c0, n_here, t, sq, srow);
    STRATA_HIP_LDS_BARRIER();
    float qr[G][8];
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const int qflip = lane & 4;
        const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
        const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
        qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
        qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
    }
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) spt[c][lane] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<1>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h)
            part[h] = k8[0] * qr[h][0] + k8[1] * qr[h][1] + k8[2] * qr[h][2] + k8[3] * qr[h][3] +
                      k8[4] * qr[h][4] + k8[5] * qr[h][5] + k8[6] * qr[h][6] + k8[7] * qr[h][7];
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float score = reduce12<false>(part, lane);
        const int head = head_of_lane(lane);
        if ((lane & 1) == 0 && head < G) spt[c][head] = score * scale;
    }
    STRATA_HIP_LDS_BARRIER();
    for (int h = warp; h < G; h += WARPS) {
        const float a = spt[lane][h], b = spt[lane + 32][h];
        const float m = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? safe_expf_fast(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? safe_expf_fast(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = isfinite(m) ? m : -FLT_MAX; part_l[slot * G + h] = isfinite(l) ? l : 0.0f; }
    }
    STRATA_HIP_LDS_BARRIER();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    for (int c = 0; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float v = load_v1<1, false>(p, srow[c], t);
        fold_cell_v3<G>(acc, &spt[c][0], v);
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
#endif  // !defined(__HIPCC__)

// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool NT_KV = false>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* __restrict__ q, const QsaAttnPools& p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ step, int n_kv_heads,
                                                      int page_size, float scale, float* __restrict__ part_acc,
                                                      float* __restrict__ part_m, float* __restrict__ part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // batched form: query blockIdx.z, with its own q row, selection, step and scratch
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    if (ids) ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ __align__(16) float sp[G][CHUNK + 1];            // +1 stride eliminates 12-way LDS bank conflicts on score writes
    __shared__ __align__(16) long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    static_assert(sizeof(sq) + sizeof(sp) + sizeof(srow) <= kGfx1101MaxLdsBytes,
                  "qsa_decode_attn chunk LDS exceeds gfx1101 64 KB/CU");
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    stage_q_and_srow<true>(q, p, ids, kvh, n_kv_heads, page_size, c0, n_here, t, sq, srow);
    STRATA_HIP_LDS_BARRIER();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = NC_;   // CUDA 2 (4 measured slower on a V100: the registers cost occupancy); HIP gfx103x 8
    const int hd = head_of_lane(lane);
    for (int i = 0; i < CHUNK / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE, NT_KV>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
            const int qflip = lane & 4;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = dot8_q4(kk[j], qa, qb);
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {   // a masked or out-of-range cell in the group: one cell at a time
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE, NT_KV>(p, false, srow[c], lane * 8, k8);
                float part[16];
                const int qflip = lane & 4;
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + qflip]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + (qflip ^ 4)]);
                    part[h] = dot8_q4(k8, qa, qb);
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    constexpr int kVScGroups = (KV_MODE == 1) ? (HD / KV_Q8_GROUP) : ((KV_MODE >= 2) ? (HD / QK4_0) : 0);
    static_assert(CHUNK * G + kVScGroups * CHUNK <= G * HD, "spt + sv_scale exceeds dead sq LDS");
    float (*const sv_scale)[CHUNK] = reinterpret_cast<float (*)[CHUNK]>(&sq[0][0] + CHUNK * G);
    if constexpr (KV_MODE >= 1) stage_v_scales_lds<KV_MODE, NT_KV>(p, srow, n_here, t, sv_scale);
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    const bool valid_a = (lane < n_here && srow[lane] >= 0);
    const bool valid_b = (lane + 32 < n_here && srow[lane + 32] >= 0);
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = valid_a ? safe_expf_fast(a - m) : 0.0f;
        const float eb = valid_b ? safe_expf_fast(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = isfinite(m) ? m : -FLT_MAX; part_l[slot * G + h] = isfinite(l) ? l : 0.0f; }
    }
    STRATA_HIP_LDS_BARRIER();
    // values: thread t owns dimension t for all 12 heads.
    const int vsc_idx = (KV_MODE == 1) ? (t / KV_Q8_GROUP) : (t / QK4_0);
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) folds that group scalarly without abandoning batching for later groups.
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) {
            for (int k = 0; k < 4; ++k) {
                const long long rk = srow[c + k];
                if (rk >= 0) {
                    const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c + k] : 0.0f;
                    fold(c + k, load_v1_prescaled<KV_MODE, NT_KV>(p, rk, t, sc));
                }
            }
            continue;
        }
        const float4 ds = (KV_MODE >= 1) ? *reinterpret_cast<const float4*>(&sv_scale[vsc_idx][c]) : make_float4(0.f, 0.f, 0.f, 0.f);
        float v0, v1, v2, v3;
        load_v4_prescaled<KV_MODE, NT_KV>(p, r0, r1, r2, r3, t, ds, v0, v1, v2, v3);
        fold(c, v0);
        fold(c + 1, v1);
        fold(c + 2, v2);
        fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        const float sc = (KV_MODE >= 1) ? sv_scale[vsc_idx][c] : 0.0f;
        fold(c, load_v1_prescaled<KV_MODE, NT_KV>(p, srow[c], t, sc));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_kernel_pre75(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* __restrict__ part_acc,
                                                                   float* __restrict__ part_m,
                                                                   float* __restrict__ part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, NT_KV>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                                     n_chunks, cap, scratch_stride);
}

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_slots_pre75_kernel(
    const float* __restrict__ q, QsaAttnSlotPools ps, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, NT_KV>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                                     part_m, part_l, n_chunks, cap, scratch_stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool NT_KV = false>
__global__ void STRATA_QSA_ATTN_LAUNCH_BOUNDS(THREADS, 2) attn_chunk_rows_pre75_kernel(
    const float* __restrict__ q, QsaAttnPoolsRows rows, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, NT_KV>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                                     part_m, part_l, n_chunks, cap, scratch_stride);
}
#endif  // STRATA_ATTN_PRE75_BUILT
