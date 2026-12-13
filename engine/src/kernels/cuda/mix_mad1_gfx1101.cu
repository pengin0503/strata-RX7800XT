// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/kernels/cuda/mix_mad1_gfx1101.cu
// Native RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1:
// - FWHT128 vector transform
// - v2 Zero-atomicAdd sub-run parallel mix.mad1 (u2/u3/u4/u5) GEMV
// - Batched top-K heterogeneous-bitwidth MoE (gate_up + fused SwiGLU/FWHT128 + weighted down)
// - i8 + BF16 Group128 GEMV (lm_head.weight)
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hipblaslt/hipblaslt.h>
#include <mutex>
#include <unordered_map>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kRunRows = 256;
constexpr int kChunkRows = 16;
constexpr int kBlockK = 128;
constexpr uint32_t kStateMask = 0xFFFu;  // L = 12

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "mix_mad1_gfx1101.cu requires Wave32 on gfx1101");
#endif

// WGP-safe LDS-only barrier (lgkmcnt(0) + s_barrier; leaves global VMEM prefetches in flight).
__device__ __forceinline__ void mix_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template <int Off>
__device__ __forceinline__ float wave32_dpp_xor_f32(float v) {
    const int iv = __float_as_int(v);
    if constexpr (Off == 16) {
        return __int_as_float(
            __builtin_amdgcn_permlanex16(iv, iv, 0x76543210u, 0xfedcba98u, false, false));
    } else {
        static_assert(Off == 1 || Off == 2 || Off == 4 || Off == 8,
                      "wave32_dpp_xor_f32 offset must be in {1,2,4,8,16}");
        return __int_as_float(__builtin_amdgcn_mov_dpp(iv, 0x160 | Off, 0xf, 0xf, false));
    }
}

// Pure RDNA 3 (gfx1101) Wave32 DPP butterfly sum reduction: zero LDS / zero ds_bpermute.
// Exact sum available in all 32 lanes (including lane 0).
__device__ __forceinline__ float wave32_sum_dpp(float v) {
    v += wave32_dpp_xor_f32<1>(v);
    v += wave32_dpp_xor_f32<2>(v);
    v += wave32_dpp_xor_f32<4>(v);
    v += wave32_dpp_xor_f32<8>(v);
    v += wave32_dpp_xor_f32<16>(v);
    return v;
}

inline bool env_mix_dpp_reduce() {
    const char* v = std::getenv("STRATA_MIX_DPP_REDUCE");
    return !(v && std::atoi(v) == 0);
}

inline bool env_mix_moe_down_w2() {
    const char* v = std::getenv("STRATA_MIX_MOE_DOWN_W2");
    return !(v && std::atoi(v) == 0);
}

inline bool env_mix_pf_wmma_v2() {
    const char* v = std::getenv("STRATA_MIX_PF_WMMA_V2");
    return !(v && std::atoi(v) == 0);
}

inline bool env_mix_wmma_64x32() {
    const char* v = std::getenv("STRATA_MIX_WMMA_64X32");
    return v && std::atoi(v) != 0;
}

__device__ __forceinline__ float mad1_decode_q(uint32_t state, uint32_t mad_a, uint32_t mad_b) {
    // RDNA 3 full-rate decode (zero quarter-rate 32-bit integer multiplies!):
    // v_mad_u32_u24 + v_and_b32 + v_sad_u8(m, 0, -126) fuses the -126 bias into v_sad_u8!
    const uint32_t p = __umul24(state, mad_a) + mad_b;
    const uint32_t m = p & 0x3F3F3F3Fu;
    const int q = static_cast<int>(__builtin_amdgcn_sad_u8(m, 0u, static_cast<uint32_t>(-126)));
    return static_cast<float>(q);
}

template <int B>
__device__ __forceinline__ uint32_t load_raw_word(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    if constexpr (B == 2) {
        return static_cast<uint32_t>(blk_row_ptr[lane]);
    } else if constexpr (B == 4) {
        return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk_row_ptr)[lane]);
    } else if constexpr (B == 3) {
        // Direct unaligned 16-bit load: 12 bits always fit inside 2 bytes [byte_off..byte_off+1] (max 47 < 48).
        // Eliminates 2x ds_bpermute (__shfl) per row on gfx1101!
        const uint32_t byte_off = (static_cast<uint32_t>(lane) * 3u) >> 1;
        uint16_t v;
        __builtin_memcpy(&v, blk_row_ptr + byte_off, sizeof(uint16_t));
        return static_cast<uint32_t>(v) >> ((lane & 1) << 2);
    } else if constexpr (B == 5) {
        // Direct 32-bit load: 20 bits fit in 4 bytes [byte_off..byte_off+3] (lane 31 loads at 76, >>12).
        // Eliminates 2x ds_bpermute (__shfl) per row on gfx1101!
        const uint32_t byte_off = (lane < 31) ? ((static_cast<uint32_t>(lane) * 5u) >> 1) : 76u;
        const uint32_t sh = (lane < 31) ? static_cast<uint32_t>((lane & 1) << 2) : 12u;
        uint32_t v;
        __builtin_memcpy(&v, blk_row_ptr + byte_off, sizeof(uint32_t));
        return v >> sh;
    } else {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * (4u * B);
        const uint32_t byte_off = bit_pos >> 3;
        const uint32_t bit_shift = bit_pos & 7u;
        uint32_t word = static_cast<uint32_t>(blk_row_ptr[byte_off]) |
                        (static_cast<uint32_t>(blk_row_ptr[byte_off + 1]) << 8);
        return word >> bit_shift;
    }
}

template <int B>
__device__ __forceinline__ uint32_t unpack_4codes(uint32_t w_raw, int lane) {
    (void)lane;
    return w_raw;
}

// Prefill LDS-dequant variant: coalesced 32-bit loads + ds_bpermute avoids unaligned L0 pressure
// alongside heavy LDS stores in mix_mad1_moe_prefill_wmma_bm64_split_kernel.
template <int B>
__device__ __forceinline__ uint32_t load_raw_word_prefill(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    if constexpr (B == 3) {
        return (lane < 12) ? reinterpret_cast<const uint32_t*>(blk_row_ptr)[lane] : 0u;
    } else if constexpr (B == 5) {
        return (lane < 20) ? reinterpret_cast<const uint32_t*>(blk_row_ptr)[lane] : 0u;
    } else {
        return load_raw_word<B>(blk_row_ptr, lane);
    }
}

template <int B>
__device__ __forceinline__ uint32_t unpack_4codes_prefill(uint32_t w_raw, int lane) {
    if constexpr (B == 3) {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * 12u;
        const int wi = static_cast<int>(bit_pos >> 5);
        const uint32_t sh = bit_pos & 31u;
        const uint32_t w0 = __shfl(w_raw, wi, 32);
        const uint32_t w1 = __shfl(w_raw, wi + 1, 32);
        return __builtin_amdgcn_alignbit(w1, w0, sh);
    } else if constexpr (B == 5) {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * 20u;
        const int wi = static_cast<int>(bit_pos >> 5);
        const uint32_t sh = bit_pos & 31u;
        const uint32_t w0 = __shfl(w_raw, wi, 32);
        const uint32_t w1 = __shfl(w_raw, wi + 1, 32);
        return __builtin_amdgcn_alignbit(w1, w0, sh);
    } else {
        return w_raw;
    }
}

template <int B>
__device__ __forceinline__ uint32_t load_4codes(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    return unpack_4codes<B>(load_raw_word<B>(blk_row_ptr, lane), lane);
}

template <int Mask>
__device__ __forceinline__ void fwht128_dpp_step(float& a0, float& a1, float& a2, float& a3, int lane) {
    const float sgn = (lane & Mask) ? -1.0f : 1.0f;
    const float o0 = wave32_dpp_xor_f32<Mask>(a0);
    const float o1 = wave32_dpp_xor_f32<Mask>(a1);
    const float o2 = wave32_dpp_xor_f32<Mask>(a2);
    const float o3 = wave32_dpp_xor_f32<Mask>(a3);
    a0 = fmaf(sgn, a0, o0);
    a1 = fmaf(sgn, a1, o1);
    a2 = fmaf(sgn, a2, o2);
    a3 = fmaf(sgn, a3, o3);
}

__device__ __forceinline__ void fwht128_wave32_inplace(float& a0, float& a1, float& a2, float& a3, int lane) {
    {
        float t0 = a0 + a1, t1 = a0 - a1;
        float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    {
        float t0 = a0 + a2, t2 = a0 - a2;
        float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    fwht128_dpp_step<1>(a0, a1, a2, a3, lane);
    fwht128_dpp_step<2>(a0, a1, a2, a3, lane);
    fwht128_dpp_step<4>(a0, a1, a2, a3, lane);
    fwht128_dpp_step<8>(a0, a1, a2, a3, lane);
    fwht128_dpp_step<16>(a0, a1, a2, a3, lane);
}

__global__ void __launch_bounds__(32, 8)
fwht128_vec_kernel(const float* __restrict__ x, float* __restrict__ x_rot) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const float4 v4 = reinterpret_cast<const float4*>(x + blk * kBlockK)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(x_rot + blk * kBlockK)[lane] = out4;
}

// Fused SwiGLU + FWHT128 for batched top-K MoE intermediate activations:
// Grid: (n_ff / 128, top_k), Block: 32 threads (1 Wave32).
// Input:  d_gu[slot, 0..n_ff-1] = gate, d_gu[slot, n_ff..2*n_ff-1] = up
// Output: d_h_rot[slot, 0..n_ff-1] = fwht128(silu(gate) * up)
__global__ void __launch_bounds__(32, 8)
moe_swiglu_fwht128_kernel(const float* __restrict__ d_gu, float* __restrict__ d_h_rot, int n_ff) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;

    const float* gate_base = d_gu + static_cast<size_t>(slot) * (2 * n_ff) + blk * kBlockK;
    const float* up_base = gate_base + n_ff;
    const float4 gv = reinterpret_cast<const float4*>(gate_base)[lane];
    const float4 uv = reinterpret_cast<const float4*>(up_base)[lane];

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;

    fwht128_wave32_inplace(a0, a1, a2, a3, lane);

    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(d_h_rot + static_cast<size_t>(slot) * n_ff + blk * kBlockK)[lane] = out4;
}

__global__ void __launch_bounds__(32, 8)
moe_swiglu_fwht128_f16_kernel(const float* __restrict__ d_gu, uint16_t* __restrict__ d_h_rot_f16, int n_ff) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;

    const float* gate_base = d_gu + static_cast<size_t>(slot) * (2 * n_ff) + blk * kBlockK;
    const float* up_base = gate_base + n_ff;
    const float4 gv = reinterpret_cast<const float4*>(gate_base)[lane];
    const float4 uv = reinterpret_cast<const float4*>(up_base)[lane];

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;

    fwht128_wave32_inplace(a0, a1, a2, a3, lane);

    auto f2h2 = [](float x, float y) -> uint32_t {
        const __half2 h = __floats2half2_rn(x, y);
        uint32_t u;
        __builtin_memcpy(&u, &h, sizeof(uint32_t));
        return u;
    };
    reinterpret_cast<uint2*>(d_h_rot_f16 + static_cast<size_t>(slot) * n_ff + blk * kBlockK)[lane] =
        make_uint2(f2h2(a0, a1), f2h2(a2, a3));
}

// Reusable device helper: computes CHUNK_ROWS-row chunk [chunk_base..chunk_base+CHUNK_ROWS-1] of mix.mad1 GEMV.
template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS = kChunkRows, int SMEM_STRIDE = CHUNK_ROWS>
__device__ __forceinline__ void mix_mad1_chunk_device(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][SMEM_STRIDE],
    float& out_val,
    int tid) {
    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) row_acc[r] = 0.0f;

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        const float4 xv = reinterpret_cast<const float4*>(x_rot + blk_k * kBlockK)[lane];
        const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            const uint32_t c4 = load_4codes<B>(rp, lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const int row = chunk_base + r;
            const uint8_t* rp = codes + static_cast<size_t>(row) * row_bytes + blk_byte_off;
            const uint32_t c4 = load_4codes<B>(rp, lane);

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            float acc = mad1_decode_q(s0, mad_a, mad_b) * x0;
            acc = fmaf(mad1_decode_q(s1, mad_a, mad_b), x1, acc);
            acc = fmaf(mad1_decode_q(s2, mad_a, mad_b), x2, acc);
            acc = fmaf(mad1_decode_q(s3, mad_a, mad_b), x3, acc);

            // Deferred Wave32 reduction: multiply by group scale per-lane (uniform scalar load!)
            // and defer __shfl_xor until after the entire K-block loop (2x-4x fewer shuffles!).
            if constexpr (GROUP_BF16_SCALE) {
                const float gs = bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k]);
                row_acc[r] = fmaf(acc, gs, row_acc[r]);
            } else {
                row_acc[r] += acc;
            }
        }
    }

    // Reduce across Wave32 ONCE per output row after all K-blocks are accumulated.
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
        const float acc = wave32_sum_dpp(row_acc[r]);
        if (lane == 0) smem[wave_id][r] = acc;
    }
    mix_lds_barrier();

    if (tid < CHUNK_ROWS) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + tid];
        }
        out_val = sum;
    }
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int SMEM_STRIDE = kChunkRows>
__device__ __forceinline__ void mix_mad1_chunk16_device(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][SMEM_STRIDE],
    float& out_val,
    int tid) {
    mix_mad1_chunk_device<B, GROUP_BF16_SCALE, NUM_WAVES, kChunkRows, SMEM_STRIDE>(
        codes, scale_ptr, x_rot, chunk_base, K, mad_a, mad_b, smem, out_val, tid);
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS = kChunkRows>
__global__ void __launch_bounds__(NUM_WAVES * 32, (NUM_WAVES <= 4) ? 4 : 2)
mix_mad1_gemv_v2_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kSmemStride = CHUNK_ROWS + 1;  // odd stride -> zero LDS bank conflicts
    __shared__ float smem[NUM_WAVES][kSmemStride];
    const int chunk_base = blockIdx.x * CHUNK_ROWS;
    const int tid = threadIdx.x;
    float val = 0.0f;
    mix_mad1_chunk_device<B, GROUP_BF16_SCALE, NUM_WAVES, CHUNK_ROWS, kSmemStride>(
        codes, scale_ptr, x_rot, chunk_base, K, mad_a, mad_b, smem, val, tid);
    if (tid < CHUNK_ROWS) y[chunk_base + tid] = val;
}

// Batched top-K heterogeneous-bitwidth gate_up kernel:
// Grid: (2*n_ff / 16, top_k), Block: 256 threads (8 Wave32s for max K-block latency hiding).
__global__ void __launch_bounds__(256, 2)
moe_batched_gate_up_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[8][kChunkRows + 1];  // +1 pad eliminates 2-way LDS bank conflicts
    const int chunk_base = blockIdx.x * kChunkRows;
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;

    const int32_t eid = top_ids[slot];
    if (eid < 0) return;
    const Mix1ExpertDesc desc = table[eid];
    float val = 0.0f;
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk16_device<2, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 3:
            mix_mad1_chunk16_device<3, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 4:
            mix_mad1_chunk16_device<4, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        default:
            break;
    }
    if (tid < kChunkRows) {
        d_gu[static_cast<size_t>(slot) * n_out + chunk_base + tid] = val;
    }
}

// Batched top-K heterogeneous-bitwidth down + weighted combine kernel:
// Grid: (n_embd / 16), Block: 128 threads (4 Wave32s for n_ff=512).
// Loops over all top_k active experts inside the workgroup -> ZERO atomicAdd, ZERO hipMemset!
__global__ void __launch_bounds__(128, 4)
moe_batched_down_combine_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_out,
    int top_k,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[4][kChunkRows + 1];  // +1 pad eliminates 2-way LDS bank conflicts
    const int chunk_base = blockIdx.x * kChunkRows;
    const int tid = threadIdx.x;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int32_t eid = top_ids[slot];
        if (eid < 0) continue;
        const Mix1ExpertDesc desc = table[eid];
        const float* h_ptr = d_h_rot + static_cast<size_t>(slot) * n_ff;
        float val = 0.0f;
        switch (desc.bits) {
            case 2:
                mix_mad1_chunk16_device<2, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 3:
                mix_mad1_chunk16_device<3, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 4:
                mix_mad1_chunk16_device<4, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            default:
                break;
        }
        if (tid < kChunkRows) {
            total = fmaf(top_weights[slot], val, total);
        }
        if (slot + 1 < top_k) mix_lds_barrier();
    }

    if (tid < kChunkRows) {
        d_out[chunk_base + tid] = total;
    }
}

// Wave32 HIP GEMV for MIX1 v1 i8 + BF16 Group128 scale (lm_head.weight: 248320 x 2048).
// Vectorized 4-byte int32 load per lane (128 bytes/wave = 1 full 128-col group per iteration).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
mix_i8_bf16g_gemv_kernel(
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * K);
    const uint16_t* row_s = scale_bf16 + static_cast<size_t>(row) * nkb;

    float sum = 0.0f;
    for (int blk = 0; blk < nkb; ++blk) {
        const uint32_t packed = __builtin_nontemporal_load(&row_c4[blk * 32 + lane]);
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
        const float4 xv = reinterpret_cast<const float4*>(x + blk * kBlockK)[lane];

        float acc = static_cast<float>(c0) * xv.x;
        acc = fmaf(static_cast<float>(c1), xv.y, acc);
        acc = fmaf(static_cast<float>(c2), xv.z, acc);
        acc = fmaf(static_cast<float>(c3), xv.w, acc);

        // Deferred Wave32 reduction: multiply by uniform block scale per-lane (16x fewer shuffles!)
        sum = fmaf(acc, bf16_to_f32(row_s[blk]), sum);
    }

    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

// Vectorized Wave32 BF16 GEMV: 4 rows per 128-thread block (1 Wave32 per row), 8 bf16/lane/iter (uint4).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
mix_bf16_gemv_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    float sum = 0.0f;
    if ((K & 7) == 0) {
        using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
        const u32x4* row_w8 = reinterpret_cast<const u32x4*>(w_bf16 + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const u32x4 wv = __builtin_nontemporal_load(&row_w8[i]);
            const uint4 w = make_uint4(wv[0], wv[1], wv[2], wv[3]);
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xa.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
        }
    } else if ((K & 3) == 0) {
        const uint2* row_w4 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            const uint2 w = row_w4[i];
            const float4 xv = x4[i];
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xv.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xv.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xv.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xv.w, sum);
        }
    } else {
        const uint16_t* row_w1 = w_bf16 + static_cast<size_t>(row) * K;
        for (int i = lane; i < K; i += 32) {
            sum = fmaf(bf16_to_f32(row_w1[i]), x[i], sum);
        }
    }
    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

// Fused HC down (256 x 8192 BF16) + silu(t / hc) + optional inject (4 x 8192 BF16).
// Grid: (hc_rank / 4 + (w_inject ? 1 : 0)), Block: 128 (4 Wave32s, 1 Wave32 per row).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
mix_hc_down_inject_bf16_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    const float* __restrict__ hn,
    float* __restrict__ t_out,
    float* __restrict__ raw_out,
    int hc_rank,
    int hc,
    int HD) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int down_blocks = (hc_rank + 3) >> 2;
    const bool is_inject = (static_cast<int>(blockIdx.x) >= down_blocks);
    const int row = is_inject ? warp : (static_cast<int>(blockIdx.x) * 4 + warp);
    if (is_inject) {
        if (!w_inject || row >= hc) return;
    } else {
        if (row >= hc_rank) return;
    }

    const uint16_t* w_base = is_inject ? w_inject : w_down;
    const uint4* row_w8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * HD);
    const float4* x4 = reinterpret_cast<const float4*>(hn);
    const int k8 = HD >> 3;
    float sum = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 w = row_w8[i];
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xa.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
    }
    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        if (is_inject) {
            raw_out[row] = sum;
        } else {
            const float v = sum / static_cast<float>(hc);
            t_out[row] = v / (1.0f + __expf(-v));
        }
    }
}

// Fused HC up (hc*D x 256 BF16) + hc_mix (mean_c sigmoid(u[c,d]) * hn[c,d]).
// Grid: (D), Block: 128 (4 Wave32s, warp c = 0..3 handles branch c for column d).
// Each lane reads 1 single uint4 (8 bf16 = 16 B) -> 32 lanes * 8 = 256 = hc_rank!
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
mix_hc_up_mix_bf16_kernel(
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ t_in,
    const float* __restrict__ hn,
    float* __restrict__ x_out,
    int hc,
    int D,
    int hc_rank) {
    __shared__ float s_acc[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x);

    if (warp < hc) {
        const size_t row = static_cast<size_t>(warp) * D + d;
        float sum = 0.0f;
        if (hc_rank == 256) {
            // Read t[0..255] (1 KiB, L0/L1-resident) directly to avoid 4-way LDS bank conflicts & extra barrier
            const float4* t4 = reinterpret_cast<const float4*>(t_in);
            const uint4 w = reinterpret_cast<const uint4*>(w_up + row * 256u)[lane];
            const float4 xa = t4[lane * 2];
            const float4 xb = t4[lane * 2 + 1];
            sum = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)) * xa.x;
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
        } else {
            const uint16_t* row_w = w_up + row * static_cast<size_t>(hc_rank);
            for (int i = lane; i < hc_rank; i += 32) {
                sum = fmaf(bf16_to_f32(row_w[i]), t_in[i], sum);
            }
        }
        if constexpr (USE_DPP) {
            sum = wave32_sum_dpp(sum);
        } else {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor(sum, off, 32);
            }
        }
        if (lane == 0) {
            s_acc[warp] = (1.0f / (1.0f + __expf(-sum))) * hn[row];
        }
    }
    mix_lds_barrier();
    if (tid == 0) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += s_acc[c];
        x_out[d] = acc / static_cast<float>(hc);
    }
}

__global__ void __launch_bounds__(256, 4) mix_swiglu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}

__global__ void __launch_bounds__(256, 4)
mix_moe_add_shared_hc_inject_kernel(
    float* __restrict__ h,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const float s = 1.0f / (1.0f + __expf(-sg[0]));
    const float4 rv = reinterpret_cast<const float4*>(routed)[d4];
    const float4 sv = reinterpret_cast<const float4*>(shared)[d4];
    const float y0 = rv.x + s * sv.x;
    const float y1 = rv.y + s * sv.y;
    const float y2 = rv.z + s * sv.z;
    const float y3 = rv.w + s * sv.w;
    float4* h4 = reinterpret_cast<float4*>(h);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-raw[c] * inv_hc));
        const size_t idx = static_cast<size_t>(c) * D4 + d4;
        float4 hv = h4[idx];
        hv.x = fmaf(y0, w, hv.x);
        hv.y = fmaf(y1, w, hv.y);
        hv.z = fmaf(y2, w, hv.z);
        hv.w = fmaf(y3, w, hv.w);
        h4[idx] = hv;
    }
}

template <int B, bool GROUP_BF16_SCALE>
void launch_v2(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    const int nkb = K / kBlockK;
    if (N <= 1024 && (N & 7) == 0) {
        const dim3 grid(static_cast<unsigned>(N / 8));
        if (nkb <= 4) {
            hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 4, 8>), grid, dim3(4 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 8, 8>), grid, dim3(8 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>(N / kChunkRows));
    if (nkb <= 4) {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 4, kChunkRows>), grid, dim3(4 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
    } else {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 8, kChunkRows>), grid, dim3(8 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
    }
}

}  // namespace

void mix_fwht128_f32(const float* d_x, float* d_x_rot, int K, void* stream) {
    const int n_blocks = K / kBlockK;
    if (n_blocks <= 0 || !d_x || !d_x_rot) return;
    hipLaunchKernelGGL(
        fwht128_vec_kernel,
        dim3(static_cast<unsigned>(n_blocks)),
        dim3(32),
        0,
        static_cast<hipStream_t>(stream),
        d_x, d_x_rot);
}

void mix_mad1_gemv_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (N <= 0 || K <= 0 || (K % kBlockK) != 0 || (N <= 1024 ? (N & 7) != 0 : (N % kChunkRows) != 0) ||
        !d_codes || !d_scale || !d_x_rot || !d_y) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (group_bf16_scale) {
        switch (bits) {
            case 2: launch_v2<2, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 3: launch_v2<3, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 4: launch_v2<4, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 5: launch_v2<5, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: launch_v2<2, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 3: launch_v2<3, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 4: launch_v2<4, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 5: launch_v2<5, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    }
}

void mix_mad1_moe_topk_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (top_k <= 0 || n_embd <= 0 || n_ff <= 0 || (n_embd % kBlockK) != 0 || (n_ff % kBlockK) != 0 ||
        !d_gate_up_table || !d_down_table || !d_top_ids || !d_top_weights ||
        !d_x_rot || !d_gu || !d_h_rot || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n_gu = 2 * n_ff;

    // 1. FWHT128(x) once for all top_k experts (skipped when d_x == nullptr, meaning d_x_rot is pre-rotated)
    if (d_x != nullptr) {
        hipLaunchKernelGGL(
            fwht128_vec_kernel,
            dim3(static_cast<unsigned>(n_embd / kBlockK)),
            dim3(32),
            0, s,
            d_x, d_x_rot);
    }

    // 2. Batched top-K gate_up (heterogeneous u2/u3/u4 in one launch, 8 Wave32s/block)
    hipLaunchKernelGGL(
        moe_batched_gate_up_kernel,
        dim3(static_cast<unsigned>(n_gu / kChunkRows), static_cast<unsigned>(top_k)),
        dim3(256),
        0, s,
        d_gate_up_table, d_top_ids, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);

    // 3. Fused SwiGLU + FWHT128 across all top_k experts
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(top_k)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);

    // 4. Batched top-K down + weighted combine (zero atomicAdd, zero hipMemset)
    hipLaunchKernelGGL(
        moe_batched_down_combine_kernel,
        dim3(static_cast<unsigned>(n_embd / kChunkRows)),
        dim3(128),
        0, s,
        d_down_table, d_top_ids, d_top_weights, d_h_rot, d_out, top_k, n_ff, mad_a, mad_b);
}

void mix_i8_bf16g_gemv_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    if (N <= 0 || K <= 0 || !d_codes || !d_scale_bf16 || !d_x || !d_y) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_i8_bf16g_gemv_kernel<true>), grid, dim3(128), 0, s,
                           d_codes, d_scale_bf16, d_x, d_y, N, K);
    } else {
        hipLaunchKernelGGL((mix_i8_bf16g_gemv_kernel<false>), grid, dim3(128), 0, s,
                           d_codes, d_scale_bf16, d_x, d_y, N, K);
    }
}

void mix_bf16_gemv_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    if (N <= 0 || K <= 0 || !d_w_bf16 || !d_x || !d_y) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_bf16_gemv_kernel<true>), grid, dim3(128), 0, s,
                           d_w_bf16, d_x, d_y, N, K);
    } else {
        hipLaunchKernelGGL((mix_bf16_gemv_kernel<false>), grid, dim3(128), 0, s,
                           d_w_bf16, d_x, d_y, N, K);
    }
}

void mix_swiglu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n,
    void* stream) {
    if (n <= 0 || !d_gate || !d_up || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(mix_swiglu_mul_kernel, grid, dim3(256), 0, s, d_gate, d_up, d_out, n);
}

void mix_moe_add_shared_hc_inject_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int hc,
    int D,
    void* stream) {
    const int D4 = D >> 2;
    if (hc <= 0 || D4 <= 0 || !d_h || !d_routed || !d_shared || !d_sg || !d_raw) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256));
    hipLaunchKernelGGL(mix_moe_add_shared_hc_inject_kernel, grid, dim3(256), 0, s,
                       d_h, d_routed, d_shared, d_sg, d_raw, hc, D);
}

void mix_hc_down_inject_bf16_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int hc_rank,
    int hc,
    int D,
    void* stream) {
    if (hc_rank <= 0 || hc <= 0 || hc > 4 || D <= 0 || !d_w_down || !d_hn || !d_t || (d_w_inject && !d_raw)) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int down_blocks = (hc_rank + 3) >> 2;
    const int total_blocks = down_blocks + (d_w_inject ? 1 : 0);
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_hc_down_inject_bf16_kernel<true>),
                           dim3(static_cast<unsigned>(total_blocks)), dim3(128), 0, s,
                           d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
    } else {
        hipLaunchKernelGGL((mix_hc_down_inject_bf16_kernel<false>),
                           dim3(static_cast<unsigned>(total_blocks)), dim3(128), 0, s,
                           d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
    }
}

void mix_hc_up_mix_bf16_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int hc,
    int D,
    int hc_rank,
    void* stream) {
    if (hc <= 0 || hc > 4 || D <= 0 || hc_rank <= 0 || !d_w_up || !d_t || !d_hn || !d_x) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_hc_up_mix_bf16_kernel<true>),
                           dim3(static_cast<unsigned>(D)), dim3(128), 0, s,
                           d_w_up, d_t, d_hn, d_x, hc, D, hc_rank);
    } else {
        hipLaunchKernelGGL((mix_hc_up_mix_bf16_kernel<false>),
                           dim3(static_cast<unsigned>(D)), dim3(128), 0, s,
                           d_w_up, d_t, d_hn, d_x, hc, D, hc_rank);
    }
}

__global__ void mix_router_prune_mass_kernel(
    int32_t* __restrict__ d_ridx,
    float* __restrict__ d_rw,
    int N,
    int top_k,
    int min_k,
    float mass_thresh) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= N || top_k <= 1 || top_k > 16) return;
    int32_t ids[16];
    float ws[16];
    const int base = t * top_k;
    for (int k = 0; k < top_k; ++k) {
        ids[k] = d_ridx[base + k];
        ws[k] = d_rw[base + k];
    }
    for (int i = 1; i < top_k; ++i) {
        const float kw = ws[i];
        const int32_t ki = ids[i];
        int j = i - 1;
        while (j >= 0 && ws[j] < kw) {
            ws[j + 1] = ws[j];
            ids[j + 1] = ids[j];
            --j;
        }
        ws[j + 1] = kw;
        ids[j + 1] = ki;
    }
    float cum = 0.0f;
    int keep = 0;
    for (int k = 0; k < top_k; ++k) {
        cum += ws[k];
        keep = k + 1;
        if (keep >= min_k && cum >= mass_thresh) break;
    }
    const float inv_cum = (cum > 1e-12f) ? (1.0f / cum) : 1.0f;
    for (int k = 0; k < top_k; ++k) {
        if (k < keep) {
            d_ridx[base + k] = ids[k];
            d_rw[base + k] = ws[k] * inv_cum;
        } else {
            d_ridx[base + k] = -1;
            d_rw[base + k] = 0.0f;
        }
    }
}

void mix_router_prune_mass_f32(
    int32_t* d_ridx,
    float* d_rw,
    int N,
    int top_k,
    int min_k,
    float mass_thresh,
    void* stream) {
    if (!d_ridx || !d_rw || N <= 0 || top_k <= 1 || mass_thresh <= 0.0f || mass_thresh >= 0.9999f) return;
    if (min_k < 1) min_k = 1;
    if (min_k >= top_k) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int threads = 32;
    const int blocks = (N + threads - 1) / threads;
    hipLaunchKernelGGL(
        mix_router_prune_mass_kernel,
        dim3(static_cast<unsigned>(blocks)),
        dim3(static_cast<unsigned>(threads)),
        0, s,
        d_ridx, d_rw, N, top_k, min_k, mass_thresh);
}

}  // namespace strata::kernels

#include "mix_mad1_batch.cuh"
#include "mix_mad1_dedup_mtp.cuh"
#include "mix_mad1_prefill_dequant.cuh"
#include "mix_mad1_prefill_wmma.cuh"
#include "mix_mad1_lora_q8.cuh"
