#pragma once
// Split part of mix_mad1_gfx1101.cu: batched T=1..4 kernels.
namespace strata::kernels {

// ============================================================================
// Batched T-token (T = 2..4) kernels for MTP speculative verify windows
// ============================================================================
namespace {

// Full Wave32 DPP butterfly sum (zero ds_bpermute / zero LDS on GFX11/GFX12,
// ds_swizzle + permlanex16 on other AMD Wave32, __shfl_xor on Wave64,
// and __shfl_xor_sync on CUDA).
__device__ __forceinline__ float mix_batch_wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
#else
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (1 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (2 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (4 << 10) | 0x1F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), (8 << 10) | 0x1F));
#endif
    const int b16 = __float_as_int(v);
    v += __int_as_float(__builtin_amdgcn_permlanex16(b16, b16, 0x76543210u, 0xfedcba98u, false, false));
    return v;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    }
    return v;
#endif
}

__device__ __forceinline__ void mix_batch_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    mix_lds_barrier();
#else
    __syncthreads();
#endif
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(32, 8)
#else
__global__ void __launch_bounds__(32)
#endif
fwht128_batch_kernel(const float* __restrict__ x, float* __restrict__ x_rot, int K) {
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 v4 = reinterpret_cast<const float4*>(x + off)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(x_rot + off)[lane] = out4;
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS, int T>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_batch_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int N,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[NUM_WAVES][CHUNK_ROWS * T + 1];  // odd wave stride eliminates RDNA3 LDS bank conflicts
    const int chunk_base = static_cast<int>(blockIdx.x) * CHUNK_ROWS;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS][T];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) row_acc[r][t] = 0.0f;
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xv[t] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(t) * K + blk_k * kBlockK)[lane];
        }

        // Software-pipelined 4-deep VRAM prefetch across warmup + CHUNK_ROWS (hides global load latency)
        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
        uint16_t gs_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            const int row = chunk_base + p;
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(row) * row_bytes + blk_byte_off, lane);
            if constexpr (GROUP_BF16_SCALE) {
                gs_pipe[p] = bf16_scale[static_cast<size_t>(row) * nkb + blk_k];
            }
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            float gs = 1.0f;
            if constexpr (GROUP_BF16_SCALE) {
                gs = bf16_to_f32(gs_pipe[r & 3]);
            }
            if (r + 4 < CHUNK_ROWS) {
                const int nxt = chunk_base + r + 4;
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(nxt) * row_bytes + blk_byte_off, lane);
                if constexpr (GROUP_BF16_SCALE) {
                    gs_pipe[r & 3] = bf16_scale[static_cast<size_t>(nxt) * nkb + blk_k];
                }
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int t = 0; t < T; ++t) {
                float acc = q0 * xv[t].x;
                acc = fmaf(q1, xv[t].y, acc);
                acc = fmaf(q2, xv[t].z, acc);
                acc = fmaf(q3, xv[t].w, acc);
                if constexpr (GROUP_BF16_SCALE) {
                    row_acc[r][t] = fmaf(acc, gs, row_acc[r][t]);
                } else {
                    row_acc[r][t] += acc;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc = row_acc[r][t];
            acc = mix_batch_wave32_sum(acc);
            if (lane == 0) smem[wave_id][r * T + t] = acc;
        }
    }
    mix_batch_lds_barrier();

    if (tid < CHUNK_ROWS * T) {
        const int r = tid / T;
        const int t = tid % T;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + r];
        }
        y[static_cast<size_t>(t) * N + chunk_base + r] = sum;
    }
}

struct Mix1GemvMultiArgs {
    const uint8_t* codes[3];
    const void* scale[3];
    float* y[3];
    int N[3];
    int blk_end[3];
};

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS, int T, int NUM_MATS>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_multi_batch_kernel(
    Mix1GemvMultiArgs args,
    const float* __restrict__ x_rot,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[NUM_WAVES][CHUNK_ROWS * T + 1];  // odd wave stride eliminates RDNA3 LDS bank conflicts
    const int bidx = static_cast<int>(blockIdx.x);
    int mid = 0;
    int blk_off = 0;
    if constexpr (NUM_MATS >= 2) {
        if (bidx >= args.blk_end[0]) {
            mid = 1;
            blk_off = args.blk_end[0];
            if constexpr (NUM_MATS >= 3) {
                if (bidx >= args.blk_end[1]) {
                    mid = 2;
                    blk_off = args.blk_end[1];
                }
            }
        }
    }

    const uint8_t* __restrict__ codes = args.codes[mid];
    const void* __restrict__ scale_ptr = args.scale[mid];
    float* __restrict__ y = args.y[mid];
    const int N = args.N[mid];
    const int chunk_base = (bidx - blk_off) * CHUNK_ROWS;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS][T];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) row_acc[r][t] = 0.0f;
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xv[t] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(t) * K + blk_k * kBlockK)[lane];
        }

        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
        uint16_t gs_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            const int row = chunk_base + p;
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(row) * row_bytes + blk_byte_off, lane);
            if constexpr (GROUP_BF16_SCALE) {
                gs_pipe[p] = bf16_scale[static_cast<size_t>(row) * nkb + blk_k];
            }
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            float gs = 1.0f;
            if constexpr (GROUP_BF16_SCALE) {
                gs = bf16_to_f32(gs_pipe[r & 3]);
            }
            if (r + 4 < CHUNK_ROWS) {
                const int nxt = chunk_base + r + 4;
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(nxt) * row_bytes + blk_byte_off, lane);
                if constexpr (GROUP_BF16_SCALE) {
                    gs_pipe[r & 3] = bf16_scale[static_cast<size_t>(nxt) * nkb + blk_k];
                }
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int t = 0; t < T; ++t) {
                float acc = q0 * xv[t].x;
                acc = fmaf(q1, xv[t].y, acc);
                acc = fmaf(q2, xv[t].z, acc);
                acc = fmaf(q3, xv[t].w, acc);
                if constexpr (GROUP_BF16_SCALE) {
                    row_acc[r][t] = fmaf(acc, gs, row_acc[r][t]);
                } else {
                    row_acc[r][t] += acc;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc = row_acc[r][t];
            acc = mix_batch_wave32_sum(acc);
            if (lane == 0) smem[wave_id][r * T + t] = acc;
        }
    }
    mix_batch_lds_barrier();

    if (tid < CHUNK_ROWS * T) {
        const int r = tid / T;
        const int t = tid % T;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + r];
        }
        y[static_cast<size_t>(t) * N + chunk_base + r] = sum;
    }
}

template <int T, int NUM_MATS>
void launch_multi_u5_bf16_t(
    const Mix1GemvMultiArgs& args, const float* d_x_rot,
    int total_blks, int total_N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    constexpr int kBatchChunk = 8;
    const int nkb = K / kBlockK;
    const dim3 grid(static_cast<unsigned>(total_blks));
    if (nkb <= 4 || (T >= 4 && total_N >= 2048)) {
        hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 4, kBatchChunk, T, NUM_MATS>),
                           grid, dim3(4 * 32), 0, s,
                           args, d_x_rot, K, mad_a, mad_b);
    } else {
        hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 8, kBatchChunk, T, NUM_MATS>),
                           grid, dim3(8 * 32), 0, s,
                           args, d_x_rot, K, mad_a, mad_b);
    }
}

template <int B, bool GROUP_BF16_SCALE, int T>
void launch_batch_t(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    constexpr int kBatchChunk = 8;
    const int nkb = K / kBlockK;
    const dim3 grid(static_cast<unsigned>(N / kBatchChunk));
    if (nkb <= 4 || (T >= 4 && N >= 2048)) {
        hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 4, kBatchChunk, T>),
                           grid, dim3(4 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
    } else {
        hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 8, kBatchChunk, T>),
                           grid, dim3(8 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
    }
}

template <int B, bool GROUP_BF16_SCALE>
void launch_batch(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int T, int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    switch (T) {
        case 2: launch_batch_t<B, GROUP_BF16_SCALE, 2>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 3: launch_batch_t<B, GROUP_BF16_SCALE, 3>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 4: launch_batch_t<B, GROUP_BF16_SCALE, 4>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 5: launch_batch_t<B, GROUP_BF16_SCALE, 5>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        default:
            for (int t = 0; t < T; ++t) {
                launch_v2<B, GROUP_BF16_SCALE>(
                    d_codes, d_scale,
                    d_x_rot + static_cast<size_t>(t) * K,
                    d_y + static_cast<size_t>(t) * N,
                    N, K, mad_a, mad_b, s);
            }
            break;
    }
}

__global__ void __launch_bounds__(256)
moe_batched_gate_up_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int top_k,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[8][kChunkRows];
    const int chunk_base = static_cast<int>(blockIdx.x) * kChunkRows;
    const int flat_slot = static_cast<int>(blockIdx.y);  // 0 .. T*top_k - 1
    const int tok = flat_slot / top_k;
    const int tid = threadIdx.x;

    const int32_t eid = top_ids[flat_slot];
    if (eid < 0) return;
    const Mix1ExpertDesc desc = table[eid];
    const float* xr = x_rot + static_cast<size_t>(tok) * n_embd;
    float val = 0.0f;
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk16_device<2, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 3:
            mix_mad1_chunk16_device<3, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 4:
            mix_mad1_chunk16_device<4, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        default:
            break;
    }
    if (tid < kChunkRows) {
        d_gu[static_cast<size_t>(flat_slot) * n_out + chunk_base + tid] = val;
    }
}

__global__ void __launch_bounds__(128)
moe_batched_down_combine_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kDownChunk = 8;
    __shared__ float smem[4][kDownChunk];
    const int chunk_base = static_cast<int>(blockIdx.x) * kDownChunk;
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    const int32_t* tids = top_ids + static_cast<size_t>(tok) * top_k;
    const float* tw = top_weights + static_cast<size_t>(tok) * top_k;
    const float* h_base = d_h_rot + static_cast<size_t>(tok) * top_k * n_ff;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const int32_t eid = tids[slot];
        if (eid < 0) continue;
        const Mix1ExpertDesc desc = table[eid];
        const float* h_ptr = h_base + static_cast<size_t>(slot) * n_ff;
        float val = 0.0f;
        switch (desc.bits) {
            case 2:
                mix_mad1_chunk_device<2, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 3:
                mix_mad1_chunk_device<3, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 4:
                mix_mad1_chunk_device<4, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            default:
                break;
        }
        if (tid < kDownChunk) {
            total = fmaf(tw[slot], val, total);
        }
        if (slot + 1 < top_k) mix_batch_lds_barrier();
    }

    if (tid < kDownChunk) {
        d_out[static_cast<size_t>(tok) * n_embd + chunk_base + tid] = total;
    }
}

template <int T>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128)
#endif
mix_i8_bf16g_gemv_batch_kernel(
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * K);
    const uint16_t* row_s = scale_bf16 + static_cast<size_t>(row) * nkb;

    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    for (int blk = 0; blk < nkb; ++blk) {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const float f0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
        const float f1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
        const float f2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
        const float f3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
        const float gs = bf16_to_f32(row_s[blk]);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + blk * kBlockK)[lane];
            float acc = f0 * xv.x;
            acc = fmaf(f1, xv.y, acc);
            acc = fmaf(f2, xv.z, acc);
            acc = fmaf(f3, xv.w, acc);
            sum[t] = fmaf(acc, gs, sum[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        s_val = mix_batch_wave32_sum(s_val);
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row] = s_val;
        }
    }
}

template <int T>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128)
#endif
mix_bf16_gemv_batch_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    if ((K & 7) == 0) {
        const uint4* row_w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = row_w8[i];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
                const float4 xa = x4[i * 2];
                const float4 xb = x4[i * 2 + 1];
                sum[t] = fmaf(w0, xa.x, sum[t]);
                sum[t] = fmaf(w1, xa.y, sum[t]);
                sum[t] = fmaf(w2, xa.z, sum[t]);
                sum[t] = fmaf(w3, xa.w, sum[t]);
                sum[t] = fmaf(w4, xb.x, sum[t]);
                sum[t] = fmaf(w5, xb.y, sum[t]);
                sum[t] = fmaf(w6, xb.z, sum[t]);
                sum[t] = fmaf(w7, xb.w, sum[t]);
            }
        }
    } else if ((K & 3) == 0) {
        const uint2* row_w4 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K);
        const int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            const uint2 w = row_w4[i];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
                sum[t] = fmaf(w0, xv.x, sum[t]);
                sum[t] = fmaf(w1, xv.y, sum[t]);
                sum[t] = fmaf(w2, xv.z, sum[t]);
                sum[t] = fmaf(w3, xv.w, sum[t]);
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float w0 = bf16_to_f32(w_bf16[static_cast<size_t>(row) * K + i]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = fmaf(w0, x[static_cast<size_t>(t) * K + i], sum[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        s_val = mix_batch_wave32_sum(s_val);
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row] = s_val;
        }
    }
}

template <int T>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128)
#endif
mix_bf16_gemv_multi_batch_kernel(
    const uint16_t* __restrict__ w0, int N0, float* __restrict__ y0,
    const uint16_t* __restrict__ w1, int N1, float* __restrict__ y1,
    const uint16_t* __restrict__ w2, int N2, float* __restrict__ y2,
    const uint16_t* __restrict__ w3, int N3, float* __restrict__ y3,
    const float* __restrict__ x,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = static_cast<int>(blockIdx.x) * 4 + warp;

    const uint16_t* w_bf16 = nullptr;
    float* y = nullptr;
    int N = 0;
    int row = 0;
    if (g_row < N0) {
        w_bf16 = w0; y = y0; N = N0; row = g_row;
    } else if (g_row < N0 + N1) {
        w_bf16 = w1; y = y1; N = N1; row = g_row - N0;
    } else if (g_row < N0 + N1 + N2) {
        w_bf16 = w2; y = y2; N = N2; row = g_row - (N0 + N1);
    } else if (g_row < N0 + N1 + N2 + N3) {
        w_bf16 = w3; y = y3; N = N3; row = g_row - (N0 + N1 + N2);
    } else {
        return;
    }

    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    if ((K & 7) == 0) {
        const uint4* row_w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = row_w8[i];
            const float fw0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float fw1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float fw2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float fw3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
            const float fw4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
            const float fw5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
            const float fw6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
            const float fw7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
                const float4 xa = x4[i * 2];
                const float4 xb = x4[i * 2 + 1];
                sum[t] = fmaf(fw0, xa.x, sum[t]);
                sum[t] = fmaf(fw1, xa.y, sum[t]);
                sum[t] = fmaf(fw2, xa.z, sum[t]);
                sum[t] = fmaf(fw3, xa.w, sum[t]);
                sum[t] = fmaf(fw4, xb.x, sum[t]);
                sum[t] = fmaf(fw5, xb.y, sum[t]);
                sum[t] = fmaf(fw6, xb.z, sum[t]);
                sum[t] = fmaf(fw7, xb.w, sum[t]);
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            const float fw = bf16_to_f32(w_bf16[static_cast<size_t>(row) * K + i]);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                sum[t] = fmaf(fw, x[static_cast<size_t>(t) * K + i], sum[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = mix_batch_wave32_sum(sum[t]);
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row] = s_val;
        }
    }
}

template <int T>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128)
#endif
mix_hc_down_inject_bf16_batch_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    const float* __restrict__ hn,
    float* __restrict__ t_out,
    float* __restrict__ raw_out,
    int hc_rank,
    int hc,
    int HD) {
    // 1 row per block, 4 Wave32s split K=HD -> 260 blocks on 60 CUs (zero 65-block tail effect!)
    __shared__ float s_wave[4][T | 1];  // odd inner stride eliminates LDS bank conflicts at T=2,4
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const bool is_inject = (bid >= hc_rank);
    const int row = is_inject ? (bid - hc_rank) : bid;
    if (is_inject) {
        if (!w_inject || row >= hc) return;
    }

    const uint16_t* w_base = is_inject ? w_inject : w_down;
    const uint4* row_w8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * HD);
    const int k8 = HD >> 3;
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    for (int i = tid; i < k8; i += 128) {
        const uint4 w = row_w8[i];
        const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
        const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
        const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
        const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
        const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
        const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
        const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
        const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(hn + static_cast<size_t>(t) * HD);
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            sum[t] = fmaf(w0, xa.x, sum[t]);
            sum[t] = fmaf(w1, xa.y, sum[t]);
            sum[t] = fmaf(w2, xa.z, sum[t]);
            sum[t] = fmaf(w3, xa.w, sum[t]);
            sum[t] = fmaf(w4, xb.x, sum[t]);
            sum[t] = fmaf(w5, xb.y, sum[t]);
            sum[t] = fmaf(w6, xb.z, sum[t]);
            sum[t] = fmaf(w7, xb.w, sum[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        s_val = mix_batch_wave32_sum(s_val);
        if (lane == 0) s_wave[warp][t] = s_val;
    }
    mix_batch_lds_barrier();
    if (tid < T) {
        const float tot = s_wave[0][tid] + s_wave[1][tid] + s_wave[2][tid] + s_wave[3][tid];
        if (is_inject) {
            raw_out[static_cast<size_t>(tid) * hc + row] = tot;
        } else {
            const float v = tot / static_cast<float>(hc);
            t_out[static_cast<size_t>(tid) * hc_rank + row] = v / (1.0f + __expf(-v));
        }
    }
}

template <int T>
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128)
#endif
mix_hc_up_mix_bf16_batch_kernel(
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ t_in,
    const float* __restrict__ hn,
    float* __restrict__ x_out,
    int hc,
    int D) {
    // Process 4 consecutive d columns per block; read t_in (<=5 KiB, L0/L1-resident) directly
    // to eliminate 4-way s_t LDS bank conflicts & barrier, and pad s_acc inner dim to 5 (conflict-free).
    __shared__ float s_acc[4][T][5];  // [k][t][warp], padded to avoid 2-3-way bank conflicts
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * 4;
    const int HD = hc * D;

    if (warp < hc) {
        const size_t row0 = static_cast<size_t>(warp) * D + d0;
        // Issue all 4 uint4 loads of w_up in parallel before ALU
        const uint4 wv[4] = {
            reinterpret_cast<const uint4*>(w_up + (row0 + 0) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 1) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 2) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 3) * 256u)[lane],
        };
        float4 xa[T], xb[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* t4 = reinterpret_cast<const float4*>(t_in + static_cast<size_t>(t) * 256u);
            xa[t] = t4[lane * 2];
            xb[t] = t4[lane * 2 + 1];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 w = wv[k];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sum = w0 * xa[t].x;
                sum = fmaf(w1, xa[t].y, sum);
                sum = fmaf(w2, xa[t].z, sum);
                sum = fmaf(w3, xa[t].w, sum);
                sum = fmaf(w4, xb[t].x, sum);
                sum = fmaf(w5, xb[t].y, sum);
                sum = fmaf(w6, xb[t].z, sum);
                sum = fmaf(w7, xb[t].w, sum);
                sum = mix_batch_wave32_sum(sum);
                if (lane == 0) {
                    s_acc[k][t][warp] = (1.0f / (1.0f + __expf(-sum))) * hn[static_cast<size_t>(t) * HD + row0 + k];
                }
            }
        }
    }
    mix_batch_lds_barrier();
    if (tid < 4 * T) {
        const int k = tid / T;
        const int t = tid % T;
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < hc; ++c) acc += s_acc[k][t][c];
        x_out[static_cast<size_t>(t) * D + d0 + k] = acc / static_cast<float>(hc);
    }
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
__global__ void __launch_bounds__(256, 4)
#else
__global__ void __launch_bounds__(256)
#endif
mix_moe_add_shared_hc_inject_batch_kernel(
    float* __restrict__ h,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tok = static_cast<int>(blockIdx.y);
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const float s = 1.0f / (1.0f + __expf(-sg[tok]));
    const float4 rv = reinterpret_cast<const float4*>(routed + static_cast<size_t>(tok) * D)[d4];
    const float4 sv = reinterpret_cast<const float4*>(shared + static_cast<size_t>(tok) * D)[d4];
    const float y0 = rv.x + s * sv.x;
    const float y1 = rv.y + s * sv.y;
    const float y2 = rv.z + s * sv.z;
    const float y3 = rv.w + s * sv.w;
    float4* h4 = reinterpret_cast<float4*>(h + static_cast<size_t>(tok) * hc * D);
    const float* raw_t = raw + static_cast<size_t>(tok) * hc;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-raw_t[c] * inv_hc));
        const size_t idx = static_cast<size_t>(c) * D4 + d4;
        float4 hv = h4[idx];
        hv.x = fmaf(y0, w, hv.x);
        hv.y = fmaf(y1, w, hv.y);
        hv.z = fmaf(y2, w, hv.z);
        hv.w = fmaf(y3, w, hv.w);
        h4[idx] = hv;
    }
}

}  // namespace

void mix_fwht128_batch_f32(const float* d_x, float* d_x_rot, int T, int K, void* stream) {
    if (!d_x || !d_x_rot || T <= 0 || K <= 0) return;
    if (T <= 1) {
        mix_fwht128_f32(d_x, d_x_rot, K, stream);
        return;
    }
    hipLaunchKernelGGL(
        fwht128_batch_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32),
        0,
        static_cast<hipStream_t>(stream),
        d_x, d_x_rot, K);
}

void mix_mad1_gemv_batch_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int T,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (!d_codes || !d_scale || !d_x_rot || !d_y || T <= 0 || N <= 0 || K <= 0) return;
    if (T <= 1) {
        mix_mad1_gemv_f32(d_codes, d_scale, d_x_rot, d_y, N, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (group_bf16_scale) {
        switch (bits) {
            case 2: launch_batch<2, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 3: launch_batch<3, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 4: launch_batch<4, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 5: launch_batch<5, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: launch_batch<2, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 3: launch_batch<3, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 4: launch_batch<4, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 5: launch_batch<5, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    }
}

void mix_mad1_gemv_pair_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream) {
    if (T <= 0 || K <= 0 || N0 <= 0 || N1 <= 0 ||
        !d_codes0 || !d_scale0 || !d_y0 || !d_codes1 || !d_scale1 || !d_y1 || !d_x_rot) return;
    if (bits != 5 || !group_bf16_scale || T < 1 || T > 5 || (N0 & 7) != 0 || (N1 & 7) != 0) {
        mix_mad1_gemv_batch_f32(d_codes0, d_scale0, d_x_rot, d_y0, T, N0, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes1, d_scale1, d_x_rot, d_y1, T, N1, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    Mix1GemvMultiArgs args{};
    args.codes[0] = d_codes0; args.scale[0] = d_scale0; args.y[0] = d_y0; args.N[0] = N0; args.blk_end[0] = N0 / 8;
    args.codes[1] = d_codes1; args.scale[1] = d_scale1; args.y[1] = d_y1; args.N[1] = N1; args.blk_end[1] = (N0 + N1) / 8;
    const int total_blks = args.blk_end[1];
    const int total_N = N0 + N1;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (T) {
        case 1: launch_multi_u5_bf16_t<1, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 2: launch_multi_u5_bf16_t<2, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 3: launch_multi_u5_bf16_t<3, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 4: launch_multi_u5_bf16_t<4, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 5: launch_multi_u5_bf16_t<5, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        default: break;
    }
}

void mix_mad1_gemv_triple_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const uint8_t* d_codes2, const void* d_scale2, float* d_y2, int N2,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream) {
    if (T <= 0 || K <= 0 || N0 <= 0 || N1 <= 0 || N2 <= 0 ||
        !d_codes0 || !d_scale0 || !d_y0 || !d_codes1 || !d_scale1 || !d_y1 ||
        !d_codes2 || !d_scale2 || !d_y2 || !d_x_rot) return;
    if (bits != 5 || !group_bf16_scale || T < 1 || T > 5 || (N0 & 7) != 0 || (N1 & 7) != 0 || (N2 & 7) != 0) {
        mix_mad1_gemv_batch_f32(d_codes0, d_scale0, d_x_rot, d_y0, T, N0, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes1, d_scale1, d_x_rot, d_y1, T, N1, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes2, d_scale2, d_x_rot, d_y2, T, N2, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    Mix1GemvMultiArgs args{};
    args.codes[0] = d_codes0; args.scale[0] = d_scale0; args.y[0] = d_y0; args.N[0] = N0; args.blk_end[0] = N0 / 8;
    args.codes[1] = d_codes1; args.scale[1] = d_scale1; args.y[1] = d_y1; args.N[1] = N1; args.blk_end[1] = (N0 + N1) / 8;
    args.codes[2] = d_codes2; args.scale[2] = d_scale2; args.y[2] = d_y2; args.N[2] = N2; args.blk_end[2] = (N0 + N1 + N2) / 8;
    const int total_blks = args.blk_end[2];
    const int total_N = N0 + N1 + N2;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (T) {
        case 1: launch_multi_u5_bf16_t<1, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 2: launch_multi_u5_bf16_t<2, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 3: launch_multi_u5_bf16_t<3, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 4: launch_multi_u5_bf16_t<4, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 5: launch_multi_u5_bf16_t<5, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        default: break;
    }
}

void mix_mad1_moe_topk_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (!d_gate_up_table || !d_down_table || !d_top_ids || !d_top_weights || !d_x_rot || !d_gu || !d_h_rot || !d_out ||
        T <= 0 || top_k <= 0 || n_embd <= 0 || n_ff <= 0) return;
    if (T <= 1) {
        mix_mad1_moe_topk_f32(d_gate_up_table, d_down_table, d_top_ids, d_top_weights,
                              d_x, d_x_rot, d_gu, d_h_rot, d_out, top_k, n_embd, n_ff, mad_a, mad_b, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n_gu = 2 * n_ff;
    if (d_x != nullptr) {
        mix_fwht128_batch_f32(d_x, d_x_rot, T, n_embd, stream);
    }
    hipLaunchKernelGGL(
        moe_batched_gate_up_batch_kernel,
        dim3(static_cast<unsigned>(n_gu / kChunkRows), static_cast<unsigned>(T * top_k)),
        dim3(256),
        0, s,
        d_gate_up_table, d_top_ids, d_x_rot, d_gu, top_k, n_gu, n_embd, mad_a, mad_b);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(T * top_k)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);
    hipLaunchKernelGGL(
        moe_batched_down_combine_batch_kernel,
        dim3(static_cast<unsigned>(n_embd / 8), static_cast<unsigned>(T)),
        dim3(128),
        0, s,
        d_down_table, d_top_ids, d_top_weights, d_h_rot, d_out, top_k, n_embd, n_ff, mad_a, mad_b);
}

void mix_i8_bf16g_gemv_batch_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream) {
    if (!d_codes || !d_scale_bf16 || !d_x || !d_y || T <= 0 || N <= 0 || K <= 0) return;
    if (T <= 1) {
        mix_i8_bf16g_gemv_f32(d_codes, d_scale_bf16, d_x, d_y, N, K, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    switch (T) {
        case 2: hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<2>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K); break;
        case 3: hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<3>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K); break;
        case 4: hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<4>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K); break;
        case 5: hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<5>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K); break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_i8_bf16g_gemv_f32(d_codes, d_scale_bf16, d_x + static_cast<size_t>(t) * K, d_y + static_cast<size_t>(t) * N, N, K, stream);
            }
            break;
    }
}

void mix_bf16_gemv_batch_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream) {
    if (!d_w_bf16 || !d_x || !d_y || T <= 0 || N <= 0 || K <= 0) return;
    if (T <= 1) {
        mix_bf16_gemv_f32(d_w_bf16, d_x, d_y, N, K, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    switch (T) {
        case 2: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<2>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 3: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<3>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 4: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<4>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 5: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<5>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 8: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<8>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 12: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<12>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        case 16: hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<16>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K); break;
        default:
            for (int t = 0; t < T; ) {
                const int rem = T - t;
                const int step = (rem >= 4) ? 4 : rem;
                mix_bf16_gemv_batch_f32(d_w_bf16, d_x + static_cast<size_t>(t) * K, d_y + static_cast<size_t>(t) * N, step, N, K, stream);
                t += step;
            }
            break;
    }
}

void mix_bf16_gemv_quad_batch_f32(
    const uint16_t* d_w0, int N0, float* d_y0,
    const uint16_t* d_w1, int N1, float* d_y1,
    const uint16_t* d_w2, int N2, float* d_y2,
    const uint16_t* d_w3, int N3, float* d_y3,
    const float* d_x,
    int T,
    int K,
    void* stream) {
    const int Ntot = N0 + N1 + N2 + N3;
    if (!d_x || T <= 0 || K <= 0 || Ntot <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((Ntot + 3) / 4));
    switch (T) {
        case 1: hipLaunchKernelGGL((mix_bf16_gemv_multi_batch_kernel<1>), grid, dim3(128), 0, s, d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, d_w3, N3, d_y3, d_x, K); break;
        case 2: hipLaunchKernelGGL((mix_bf16_gemv_multi_batch_kernel<2>), grid, dim3(128), 0, s, d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, d_w3, N3, d_y3, d_x, K); break;
        case 3: hipLaunchKernelGGL((mix_bf16_gemv_multi_batch_kernel<3>), grid, dim3(128), 0, s, d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, d_w3, N3, d_y3, d_x, K); break;
        case 4: hipLaunchKernelGGL((mix_bf16_gemv_multi_batch_kernel<4>), grid, dim3(128), 0, s, d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, d_w3, N3, d_y3, d_x, K); break;
        case 5: hipLaunchKernelGGL((mix_bf16_gemv_multi_batch_kernel<5>), grid, dim3(128), 0, s, d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, d_w3, N3, d_y3, d_x, K); break;
        default:
            if (N0 > 0) mix_bf16_gemv_batch_f32(d_w0, d_x, d_y0, T, N0, K, stream);
            if (N1 > 0) mix_bf16_gemv_batch_f32(d_w1, d_x, d_y1, T, N1, K, stream);
            if (N2 > 0) mix_bf16_gemv_batch_f32(d_w2, d_x, d_y2, T, N2, K, stream);
            if (N3 > 0) mix_bf16_gemv_batch_f32(d_w3, d_x, d_y3, T, N3, K, stream);
            break;
    }
}

void mix_bf16_gemv_triple_batch_f32(
    const uint16_t* d_w0, int N0, float* d_y0,
    const uint16_t* d_w1, int N1, float* d_y1,
    const uint16_t* d_w2, int N2, float* d_y2,
    const float* d_x,
    int T,
    int K,
    void* stream) {
    mix_bf16_gemv_quad_batch_f32(d_w0, N0, d_y0, d_w1, N1, d_y1, d_w2, N2, d_y2, nullptr, 0, nullptr, d_x, T, K, stream);
}

void mix_hc_down_inject_bf16_batch_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int T,
    int hc_rank,
    int hc,
    int D,
    void* stream) {
    if (!d_w_down || !d_hn || !d_t || (d_w_inject && !d_raw) || T <= 0 || hc_rank <= 0 || hc <= 0 || D <= 0) return;
    if (T <= 1) {
        mix_hc_down_inject_bf16_f32(d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, D, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int total_blocks = hc_rank + (d_w_inject ? hc : 0);
    const dim3 grid(static_cast<unsigned>(total_blocks));
    switch (T) {
        case 2: hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<2>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D); break;
        case 3: hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<3>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D); break;
        case 4: hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<4>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D); break;
        case 5: hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<5>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D); break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_hc_down_inject_bf16_f32(
                    d_w_down, d_w_inject,
                    d_hn + static_cast<size_t>(t) * hc * D,
                    d_t + static_cast<size_t>(t) * hc_rank,
                    d_raw ? (d_raw + static_cast<size_t>(t) * hc) : nullptr,
                    hc_rank, hc, D, stream);
            }
            break;
    }
}

void mix_hc_up_mix_bf16_batch_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int T,
    int hc,
    int D,
    int hc_rank,
    void* stream) {
    if (!d_w_up || !d_t || !d_hn || !d_x || T <= 0 || hc <= 0 || D <= 0 || hc_rank <= 0) return;
    if (T <= 1) {
        mix_hc_up_mix_bf16_f32(d_w_up, d_t, d_hn, d_x, hc, D, hc_rank, stream);
        return;
    }
    if (hc > 4 || (D & 3) != 0 || hc_rank != 256) {
        for (int t = 0; t < T; ++t) {
            mix_hc_up_mix_bf16_f32(
                d_w_up,
                d_t + static_cast<size_t>(t) * static_cast<size_t>(hc_rank),
                d_hn + static_cast<size_t>(t) * hc * D,
                d_x + static_cast<size_t>(t) * D,
                hc, D, hc_rank, stream);
        }
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(D / 4));
    switch (T) {
        case 2: hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<2>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D); break;
        case 3: hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<3>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D); break;
        case 4: hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<4>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D); break;
        case 5: hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<5>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D); break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_hc_up_mix_bf16_f32(
                    d_w_up,
                    d_t + static_cast<size_t>(t) * 256u,
                    d_hn + static_cast<size_t>(t) * hc * D,
                    d_x + static_cast<size_t>(t) * D,
                    hc, D, hc_rank, stream);
            }
            break;
    }
}

void mix_moe_add_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int hc,
    int D,
    void* stream) {
    if (!d_h || !d_routed || !d_shared || !d_sg || !d_raw || T <= 0 || hc <= 0 || D <= 0) return;
    if (T <= 1) {
        mix_moe_add_shared_hc_inject_f32(d_h, d_routed, d_shared, d_sg, d_raw, hc, D, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(T));
    hipLaunchKernelGGL(mix_moe_add_shared_hc_inject_batch_kernel, grid, dim3(256), 0, s,
                       d_h, d_routed, d_shared, d_sg, d_raw, hc, D);
}

}  // namespace strata::kernels
