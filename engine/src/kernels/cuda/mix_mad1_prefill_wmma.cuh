#pragma once
// Split part of mix_mad1_gfx1101.cu: prefill MoE WMMA, BM64 template split, GPU router plan, and LoRA kernels.
namespace strata::kernels {

void mix_moe_swiglu_fwht128_batch_f32(const float* d_gu, float* d_h_rot, int count, int n_ff, void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(count)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);
}

void mix_moe_swiglu_fwht128_batch_f16(const float* d_gu, uint16_t* d_h_rot_f16, int count, int n_ff, void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_f16_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(count)),
        dim3(32),
        0, s,
        d_gu, d_h_rot_f16, n_ff);
}

namespace {
__global__ void __launch_bounds__(128)
mix_quantize_i8_to_q4_indexed_kernel(
    const int8_t* __restrict__ i8_codes,
    const uint16_t* __restrict__ i8_scale_bf16,
    const int32_t* __restrict__ row_ids,
    uint8_t* __restrict__ q4_codes,
    uint16_t* __restrict__ q4_scale_bf16,
    int N_sub,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int dst_row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (dst_row >= N_sub) return;
    const int src_row = row_ids[dst_row];

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(i8_codes + static_cast<size_t>(src_row) * K);
    const uint16_t* row_si = i8_scale_bf16 + static_cast<size_t>(src_row) * nkb;
    uint32_t* row_q4_u32 = reinterpret_cast<uint32_t*>(q4_codes + static_cast<size_t>(dst_row) * (K >> 1));
    uint16_t* row_so = q4_scale_bf16 + static_cast<size_t>(dst_row) * nkb;

    auto quant_blk = [&](int blk) -> uint16_t {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);

        int a0 = c0 < 0 ? -static_cast<int>(c0) : static_cast<int>(c0);
        int a1 = c1 < 0 ? -static_cast<int>(c1) : static_cast<int>(c1);
        int a2 = c2 < 0 ? -static_cast<int>(c2) : static_cast<int>(c2);
        int a3 = c3 < 0 ? -static_cast<int>(c3) : static_cast<int>(c3);
        int m = max(max(a0, a1), max(a2, a3));
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
        m = max(m, __builtin_amdgcn_permlanex16(m, m, 0x76543210u, 0xfedcba98u, false, false));
        m = max(m, __builtin_amdgcn_mov_dpp(m, 0x168, 0xF, 0xF, false));
        m = max(m, __builtin_amdgcn_mov_dpp(m, 0x164, 0xF, 0xF, false));
        m = max(m, __builtin_amdgcn_mov_dpp(m, 0x162, 0xF, 0xF, false));
        m = max(m, __builtin_amdgcn_mov_dpp(m, 0x161, 0xF, 0xF, false));
#else
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = max(m, __shfl_xor(m, off, 32));
        }
#endif

        const float inv = (m > 0) ? (7.0f / static_cast<float>(m)) : 0.0f;
        if (lane == 0) {
            const float ns = bf16_to_f32(row_si[blk]) * (static_cast<float>(m) * (1.0f / 7.0f));
            row_so[blk] = f32_to_bf16_rn(ns);
        }
        const uint32_t n0 = quant_q4_nib(c0, inv);
        const uint32_t n1 = quant_q4_nib(c1, inv);
        const uint32_t n2 = quant_q4_nib(c2, inv);
        const uint32_t n3 = quant_q4_nib(c3, inv);
        return static_cast<uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
    };

    const int nkb2 = nkb >> 1;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint16_t lo = quant_blk(blk2 * 2);
        const uint16_t hi = quant_blk(blk2 * 2 + 1);
        row_q4_u32[blk2 * 32 + lane] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    if ((nkb & 1) != 0) {
        uint16_t* row_q4_u16 = reinterpret_cast<uint16_t*>(q4_codes + static_cast<size_t>(dst_row) * (K >> 1));
        row_q4_u16[nkb2 * 64 + lane] = quant_blk(nkb - 1);
    }
}

__global__ void __launch_bounds__(32)
mix_remap_token_id_kernel(int32_t* __restrict__ d_arg, const int32_t* __restrict__ row_ids, int N_sub) {
    if (threadIdx.x == 0) {
        const int idx = d_arg[0];
        d_arg[0] = (idx >= 0 && idx < N_sub) ? row_ids[idx] : 0;
    }
}
}  // namespace

void mix_quantize_i8_to_q4_indexed_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    const int32_t* d_row_ids,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N_sub,
    int K,
    void* stream) {
    if (!d_i8_codes || !d_i8_scale_bf16 || !d_row_ids || !d_q4_codes || !d_q4_scale_bf16 ||
        N_sub <= 0 || K <= 0 || (K % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_sub + 3) / 4));
    hipLaunchKernelGGL(
        mix_quantize_i8_to_q4_indexed_kernel,
        grid,
        dim3(128),
        0, s,
        d_i8_codes, d_i8_scale_bf16, d_row_ids, d_q4_codes, d_q4_scale_bf16, N_sub, K);
}

void mix_remap_token_id_f32(int32_t* d_arg, const int32_t* d_row_ids, int N_sub, void* stream) {
    if (!d_arg || !d_row_ids || N_sub <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(mix_remap_token_id_kernel, dim3(1), dim3(32), 0, s, d_arg, d_row_ids, N_sub);
}

namespace {
__global__ void __launch_bounds__(256)
mix_add_bcast_kernel(
    const float* __restrict__ h2,
    const float* __restrict__ e2,
    float* __restrict__ R,
    int hc,
    int D) {
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int t = static_cast<int>(blockIdx.y);
    const float* e_row = e2 + static_cast<size_t>(t) * D;
    const size_t t_base = static_cast<size_t>(t) * hc * D;
    const bool vec_ok =
        ((D & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(e_row) |
           reinterpret_cast<uintptr_t>(h2 + t_base) |
           reinterpret_cast<uintptr_t>(R + t_base)) & 15u) == 0u);
    if (vec_ok) {
        const int D4 = D >> 2;
        if (idx >= D4) return;
        const float4 ev = reinterpret_cast<const float4*>(e_row)[idx];
        for (int c = 0; c < hc; ++c) {
            const size_t off = t_base + static_cast<size_t>(c) * D;
            const float4 hv = reinterpret_cast<const float4*>(h2 + off)[idx];
            reinterpret_cast<float4*>(R + off)[idx] = make_float4(hv.x + ev.x, hv.y + ev.y, hv.z + ev.z, hv.w + ev.w);
        }
        return;
    }
    if (idx >= D) return;
    const float ev = e_row[idx];
    for (int c = 0; c < hc; ++c) {
        const size_t off = t_base + static_cast<size_t>(c) * D;
        R[off + idx] = h2[off + idx] + ev;
    }
}
}  // namespace

void mix_add_bcast_f32(
    const float* d_h2,
    const float* d_e2,
    float* d_R,
    int T,
    int hc,
    int D,
    void* stream) {
    if (T <= 0 || hc <= 0 || D <= 0 || !d_h2 || !d_e2 || !d_R) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool vec_ok =
        ((D & 3) == 0) &&
        (((reinterpret_cast<uintptr_t>(d_e2) |
           reinterpret_cast<uintptr_t>(d_h2) |
           reinterpret_cast<uintptr_t>(d_R)) & 15u) == 0u);
    const int n_work = vec_ok ? (D >> 2) : D;
    hipLaunchKernelGGL(
        mix_add_bcast_kernel,
        dim3(static_cast<unsigned>((n_work + 255) / 256), static_cast<unsigned>(T)),
        dim3(256),
        0, s,
        d_h2, d_e2, d_R, hc, D);
}

namespace {

__global__ void __launch_bounds__(256, 4)
mix_lm_head_lora_stage1_f16_kernel(
    const uint16_t* __restrict__ A_f16,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int D) {
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* a_row = A_f16 + static_cast<size_t>(r) * D;
    const float* x_row = x + static_cast<size_t>(t) * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        sum = fmaf(__half2float(__ushort_as_half(a_row[d])), x_row[d], sum);
    }
    // Wave32 DPP reduction
    sum = wave32_sum_dpp(sum);
    __shared__ float s_wave[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_wave[wid] = sum;
    mix_lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wave[w];
        z[t * R + r] = tot;
    }
}

template <int T_CONST>
__global__ void __launch_bounds__(256, 4)
mix_lm_head_lora_stage2_f16_kernel(
    const uint16_t* __restrict__ B_f16,
    const float* __restrict__ z,
    float* __restrict__ logits,
    int V,
    int R,
    float eff_scale) {
    __shared__ float s_z[320];
    const int tid = static_cast<int>(threadIdx.x);
    const int tr = T_CONST * R;
    for (int i = tid; i < tr; i += 256) {
        s_z[i] = z[i];
    }
    mix_lds_barrier();

    const int v = static_cast<int>(blockIdx.x) * 256 + tid;
    if (v >= V) return;

    const uint16_t* b_row = B_f16 + static_cast<size_t>(v) * R;
    float acc[T_CONST];
#pragma unroll
    for (int t = 0; t < T_CONST; ++t) acc[t] = 0.0f;

    for (int r = 0; r < R; ++r) {
        const float b = __half2float(__ushort_as_half(b_row[r]));
#pragma unroll
        for (int t = 0; t < T_CONST; ++t) {
            acc[t] = fmaf(b, s_z[t * R + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T_CONST; ++t) {
        logits[static_cast<size_t>(t) * V + v] = fmaf(eff_scale, acc[t], logits[static_cast<size_t>(t) * V + v]);
    }
}

__global__ void __launch_bounds__(256)
mix_gather_f16_rows_kernel(
    const uint16_t* __restrict__ src,
    const int32_t* __restrict__ ids,
    uint16_t* __restrict__ dst,
    int n_rows,
    int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(n_rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const int src_r = ids[r];
    dst[idx] = (src_r >= 0) ? src[static_cast<size_t>(src_r) * cols + c] : static_cast<uint16_t>(0);
}

}  // namespace

void mix_lm_head_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_logits,
    int T,
    int V,
    int R,
    int D,
    float eff_scale,
    void* stream) {
    if (T <= 0 || T > 5 || V <= 0 || R <= 0 || R > 64 || D <= 0 || eff_scale == 0.0f ||
        !d_A_f16 || !d_B_f16 || !d_x || !d_z || !d_logits) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_lm_head_lora_stage1_f16_kernel,
        dim3(static_cast<unsigned>(R), static_cast<unsigned>(T)),
        dim3(256),
        0, s,
        d_A_f16, d_x, d_z, R, D);
    const dim3 grid2(static_cast<unsigned>((V + 255) / 256));
    switch (T) {
        case 1:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<1>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 2:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<2>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 3:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<3>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 4:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<4>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 5:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<5>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        default:
            break;
    }
}

void mix_gather_f16_rows_f32(
    const uint16_t* d_src,
    const int32_t* d_ids,
    uint16_t* d_dst,
    int n_rows,
    int cols,
    void* stream) {
    if (n_rows <= 0 || cols <= 0 || !d_src || !d_ids || !d_dst) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    hipLaunchKernelGGL(mix_gather_f16_rows_kernel, grid, dim3(256), 0, s, d_src, d_ids, d_dst, n_rows, cols);
}

namespace {

// Fast N=4 specialization for hc.inject (N=4, K=8192): reads X row ONCE and reuses across all 4 W rows (4x less VRAM traffic!).
__global__ void __launch_bounds__(256, 4)
mix_bf16_gemm_n4_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int K) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float* x_row = X + static_cast<size_t>(m) * K;
    const uint16_t* w0_row = W + static_cast<size_t>(0) * K;
    const uint16_t* w1_row = W + static_cast<size_t>(1) * K;
    const uint16_t* w2_row = W + static_cast<size_t>(2) * K;
    const uint16_t* w3_row = W + static_cast<size_t>(3) * K;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
        (((reinterpret_cast<uintptr_t>(w0_row) | reinterpret_cast<uintptr_t>(w1_row) |
           reinterpret_cast<uintptr_t>(w2_row) | reinterpret_cast<uintptr_t>(w3_row)) & 7u) == 0u);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int K4 = vec_aligned ? (K >> 2) : 0;
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const uint2* w0 = reinterpret_cast<const uint2*>(w0_row);
    const uint2* w1 = reinterpret_cast<const uint2*>(w1_row);
    const uint2* w2 = reinterpret_cast<const uint2*>(w2_row);
    const uint2* w3 = reinterpret_cast<const uint2*>(w3_row);
    for (int i = tid; i < K4; i += 256) {
        const float4 xv = x4[i];
        const uint2 b0 = w0[i];
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)), xv.x, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)), xv.y, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)), xv.z, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)), xv.w, s0);
        const uint2 b1 = w1[i];
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)), xv.x, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)), xv.y, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)), xv.z, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)), xv.w, s1);
        const uint2 b2 = w2[i];
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.x & 0xFFFFu)), xv.x, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.x >> 16)), xv.y, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.y & 0xFFFFu)), xv.z, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.y >> 16)), xv.w, s2);
        const uint2 b3 = w3[i];
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.x & 0xFFFFu)), xv.x, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.x >> 16)), xv.y, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.y & 0xFFFFu)), xv.z, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.y >> 16)), xv.w, s3);
    }
    for (int i = (K4 << 2) + tid; i < K; i += 256) {
        const float xv = x_row[i];
        s0 = fmaf(bf16_to_f32(w0_row[i]), xv, s0);
        s1 = fmaf(bf16_to_f32(w1_row[i]), xv, s1);
        s2 = fmaf(bf16_to_f32(w2_row[i]), xv, s2);
        s3 = fmaf(bf16_to_f32(w3_row[i]), xv, s3);
    }
    s0 = wave32_sum_dpp(s0);
    s1 = wave32_sum_dpp(s1);
    s2 = wave32_sum_dpp(s2);
    s3 = wave32_sum_dpp(s3);
    __shared__ float sw[4][8];
    if (lane == 0) {
        sw[0][wid] = s0;
        sw[1][wid] = s1;
        sw[2][wid] = s2;
        sw[3][wid] = s3;
    }
    mix_lds_barrier();
    if (tid < 4) {
        float tot = sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3]
                  + sw[tid][4] + sw[tid][5] + sw[tid][6] + sw[tid][7];
        Y[static_cast<size_t>(m) * 4 + tid] = tot;
    }
}

__global__ void __launch_bounds__(256, 4)
mix_bf16_gemm_small_n_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K) {
    const int m = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* w_row = W + static_cast<size_t>(n) * K;
    const float* x_row = X + static_cast<size_t>(m) * K;
    const bool vec_aligned =
        ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u);
    float sum = 0.0f;
    const int K4 = vec_aligned ? (K >> 2) : 0;
    for (int i = tid; i < K4; i += 256) {
        const uint2 wb = reinterpret_cast<const uint2*>(w_row)[i];
        const float4 xv = reinterpret_cast<const float4*>(x_row)[i];
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x & 0xFFFFu)), xv.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x >> 16)), xv.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y & 0xFFFFu)), xv.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y >> 16)), xv.w, sum);
    }
    for (int i = (K4 << 2) + tid; i < K; i += 256) {
        sum = fmaf(bf16_to_f32(w_row[i]), x_row[i], sum);
    }
    sum = wave32_sum_dpp(sum);
    __shared__ float s_w[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[wid] = sum;
    mix_lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        Y[static_cast<size_t>(m) * N + n] = tot;
    }
}

template <int B, int STRIDE = 136, bool SWIZZLE = false>
__device__ __forceinline__ void dequant_mad1_run16_to_lds(
    const uint8_t* __restrict__ codes,
    int row_base,
    int N_out,
    int blk_k,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    int lane,
    uint16_t sW_wave[16][STRIDE]) {
    if (row_base >= N_out) {
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            const int dst_col = SWIZZLE ? ((lane * 4) ^ ((r & 7) << 3)) : (lane * 4);
            reinterpret_cast<uint2*>(&sW_wave[r][dst_col])[0] = make_uint2(0, 0);
        }
        return;
    }
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;
    const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;

    const int run_base = (row_base / kRunRows) * kRunRows;
    const int chunk_in_run = row_base - run_base;
    uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
    for (int m = kSpan - 1; m >= 1; --m) {
        const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
        const int r_abs = run_base + r_in_run;
        w_warm[kSpan - 1 - m] = (r_abs < N_out)
            ? load_raw_word_prefill<B>(codes + static_cast<size_t>(r_abs) * row_bytes + blk_byte_off, lane)
            : 0u;
    }
    uint32_t w_pipe[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int r_abs = row_base + p;
        w_pipe[p] = (r_abs < N_out)
            ? load_raw_word_prefill<B>(codes + static_cast<size_t>(r_abs) * row_bytes + blk_byte_off, lane)
            : 0u;
    }

    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int m = 0; m < kSpan - 1; ++m) {
        const uint32_t c4 = unpack_4codes_prefill<B>(w_warm[m], lane);
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const uint32_t c4 = unpack_4codes_prefill<B>(w_pipe[r & 3], lane);
        if (r + 4 < 16) {
            const int r_pf = row_base + r + 4;
            w_pipe[r & 3] = (r_pf < N_out)
                ? load_raw_word_prefill<B>(codes + static_cast<size_t>(r_pf) * row_bytes + blk_byte_off, lane)
                : 0u;
        }
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

        const int dst_col = SWIZZLE ? ((lane * 4) ^ ((r & 7) << 3)) : (lane * 4);
        if (row_base + r < N_out) {
            reinterpret_cast<uint2*>(&sW_wave[r][dst_col])[0] = make_uint2(
                f32x2_to_f16x2(mad1_decode_q(s0, mad_a, mad_b), mad1_decode_q(s1, mad_a, mad_b)),
                f32x2_to_f16x2(mad1_decode_q(s2, mad_a, mad_b), mad1_decode_q(s3, mad_a, mad_b)));
        } else {
            reinterpret_cast<uint2*>(&sW_wave[r][dst_col])[0] = make_uint2(0, 0);
        }
    }
}

__global__ void __launch_bounds__(128, 3)
mix_mad1_moe_prefill_wmma_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    const int32_t* __restrict__ d_n_tasks = nullptr) {
    if (d_n_tasks && static_cast<int>(blockIdx.y) >= d_n_tasks[0]) return;
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int STRIDE = 136;  // 128 halfs + 8 half pad (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const Mix1PrefillTask tk = tasks[blockIdx.y];
    if (tk.count == 0) return;
    const Mix1ExpertDesc desc = table[tk.expert];
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;  // 0..3 (each wave owns 16 rows)
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    // Loader mapping for sX[32][128]: 128 threads -> 16 rows x 8 threads/row, 2 passes (r0=0..15, r1=16..31)
    const int x_row0 = tid >> 3;        // 0..15
    const int x_row1 = x_row0 + 16;     // 16..31
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        if (x_row0 < m_len) {
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col])     = mix_wmma_load_u4_checked(X_f16, eo + x_row0, K, k0 + x_col);
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col + 8]) = mix_wmma_load_u4_checked(X_f16, eo + x_row0, K, k0 + x_col + 8);
        } else {
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col])     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col + 8]) = make_uint4(0, 0, 0, 0);
        }
        if (m_len > 16) {
            if (x_row1 < m_len) {
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col])     = mix_wmma_load_u4_checked(X_f16, eo + x_row1, K, k0 + x_col);
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col + 8]) = mix_wmma_load_u4_checked(X_f16, eo + x_row1, K, k0 + x_col + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col + 8]) = make_uint4(0, 0, 0, 0);
            }
        }

        switch (desc.bits) {
            case 2: dequant_mad1_run16_to_lds<2>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 3: dequant_mad1_run16_to_lds<3>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 5: dequant_mad1_run16_to_lds<5>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            default: dequant_mad1_run16_to_lds<4>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
        }
        mix_lds_barrier();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (m_len > 16) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 b = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
            }
        }
#endif
        if (blk_k + 1 < nkb) mix_lds_barrier();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) {
                Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            }
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) {
                    Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
                }
            }
        }
    }
}

// Wave 9B: BM=64 variant of fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE Prefill.
// Cuts MAD1 weight VRAM loads + dequantization ALU work in HALF for experts with > 32 tokens.
__global__ void __launch_bounds__(128, 2)
mix_mad1_moe_prefill_wmma_bm64_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    const int32_t* __restrict__ d_n_tasks = nullptr) {
    if (d_n_tasks && static_cast<int>(blockIdx.y) >= d_n_tasks[0]) return;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STRIDE = 136;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const Mix1PrefillTask tk = tasks[blockIdx.y];
    if (tk.count == 0) return;
    const Mix1ExpertDesc desc = table[tk.expert];
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    const int x_row0 = tid >> 3;        // 0..15
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        auto load_strip = [&](int base_r) {
            const int r = base_r + x_row0;
            if (r < m_len) {
                *reinterpret_cast<uint4*>(&sX[r][x_col])     = mix_wmma_load_u4_checked(X_f16, eo + r, K, k0 + x_col);
                *reinterpret_cast<uint4*>(&sX[r][x_col + 8]) = mix_wmma_load_u4_checked(X_f16, eo + r, K, k0 + x_col + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[r][x_col])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[r][x_col + 8]) = make_uint4(0, 0, 0, 0);
            }
        };
        load_strip(0);
        if (m_len > 16) load_strip(16);
        if (m_len > 32) load_strip(32);
        if (m_len > 48) load_strip(48);

        switch (desc.bits) {
            case 2: dequant_mad1_run16_to_lds<2>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 3: dequant_mad1_run16_to_lds<3>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 5: dequant_mad1_run16_to_lds<5>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            default: dequant_mad1_run16_to_lds<4>(desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
        }
        mix_lds_barrier();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (m_len > 48) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][kk]);
                const mix_h16 a3 = mix_wmma_ld16(&sX[48 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b, acc3);
            }
        } else if (m_len > 32) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
            }
        } else if (m_len > 16) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
            }
        }
#endif
        if (blk_k + 1 < nkb) mix_lds_barrier();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
            }
            if (m_len > 32) {
                const int m2 = 32 + 2 * v + half;
                if (m2 < m_len) Y_f32[static_cast<size_t>(eo + m2) * N_out + col] = acc2[v] * sc;
            }
            if (m_len > 48) {
                const int m3 = 48 + 2 * v + half;
                if (m3 < m_len) Y_f32[static_cast<size_t>(eo + m3) * N_out + col] = acc3[v] * sc;
            }
        }
    }
}

// Wave 9C: Prefill router post-pass (softmax + top-K + shared-expert gate sigmoid) after WMMA logits[N, E].
// 1 Wave32 per token -> < 0.05 ms for N=2048 (replaces 442 ms scalar k_router GEMV).
__global__ void __launch_bounds__(32, 8)
mix_router_topk_sg_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ x,
    const float* __restrict__ sgw,
    float* __restrict__ sg_out,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int D,
    int top_k,
    int norm_topk) {
    const int tok = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    // 1. Shared-expert gate raw logit: sg = dot(sgw, x[tok])
    // (Matches q4_router.cu; sigmoid is applied downstream in mix_pf_moe_combine_hc_inject_f32.)
    const float* x_row = x + static_cast<size_t>(tok) * D;
    const bool sg_aligned =
        (((reinterpret_cast<uintptr_t>(x_row) | reinterpret_cast<uintptr_t>(sgw)) & 15u) == 0u);
    const float4* x4 = reinterpret_cast<const float4*>(x_row);
    const float4* s4 = reinterpret_cast<const float4*>(sgw);
    const int d4 = sg_aligned ? (D >> 2) : 0;
    float sg_acc = 0.0f;
    for (int i = lane; i < d4; i += 32) {
        const float4 xv = x4[i];
        const float4 sv = s4[i];
        sg_acc = fmaf(xv.x, sv.x, sg_acc);
        sg_acc = fmaf(xv.y, sv.y, sg_acc);
        sg_acc = fmaf(xv.z, sv.z, sg_acc);
        sg_acc = fmaf(xv.w, sv.w, sg_acc);
    }
    for (int i = (d4 << 2) + lane; i < D; i += 32) {
        sg_acc = fmaf(x_row[i], sgw[i], sg_acc);
    }
    sg_acc = wave32_sum_dpp(sg_acc);
    if (lane == 0) {
        sg_out[tok] = sg_acc;
    }

    // 2. Softmax over E <= 256 logits (8 elements per lane)
    const float* row = logits + static_cast<size_t>(tok) * E;
    float p[8];
    float vmax = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        const float v = (e < E) ? row[e] : -1e30f;
        p[i] = v;
        if (v > vmax) vmax = v;
    }
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    vmax = fmaxf(vmax, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(vmax), __float_as_int(vmax), 0x76543210u, 0xfedcba98u, false, false)));
    vmax = fmaxf(vmax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vmax), 0x168, 0xF, 0xF, false)));
    vmax = fmaxf(vmax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vmax), 0x164, 0xF, 0xF, false)));
    vmax = fmaxf(vmax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vmax), 0x162, 0xF, 0xF, false)));
    vmax = fmaxf(vmax, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(vmax), 0x161, 0xF, 0xF, false)));
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor(vmax, off, 32));
    }
#endif
    float esum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        if (e < E) {
            p[i] = __expf(p[i] - vmax);
            esum += p[i];
        } else {
            p[i] = 0.0f;
        }
    }
    esum = wave32_sum_dpp(esum);
    const float inv_s = (esum > 0.0f) ? (1.0f / esum) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_s;

    // 3. Exact Top-K selection (tie-break: smaller expert id wins)
    const int eff_k = (top_k > 16) ? 16 : (top_k < 0 ? 0 : top_k);
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < eff_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
        {
            const float ov = __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(mv), __float_as_int(mv), 0x76543210u, 0xfedcba98u, false, false));
            const int oi = __builtin_amdgcn_permlanex16(mi, mi, 0x76543210u, 0xfedcba98u, false, false);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
#define STRATA_MIX_DPP_ARGMAX(CTRL) do { \
            const float ov = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(mv), (CTRL), 0xF, 0xF, false)); \
            const int oi = __builtin_amdgcn_mov_dpp(mi, (CTRL), 0xF, 0xF, false); \
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; } \
        } while (0)
        STRATA_MIX_DPP_ARGMAX(0x168);
        STRATA_MIX_DPP_ARGMAX(0x164);
        STRATA_MIX_DPP_ARGMAX(0x162);
        STRATA_MIX_DPP_ARGMAX(0x161);
#undef STRATA_MIX_DPP_ARGMAX
#else
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(mv, off, 32);
            const int oi = __shfl_xor(mi, off, 32);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
#endif
        chosen[k] = (mi >= 0 && mi < E) ? mv : 0.0f;
        cidx[k] = (mi >= 0 && mi < E) ? mi : 0;
        csum += chosen[k];
        if (mi >= 0 && mi < E && (mi & 31) == lane) {
            const int slot = mi >> 5;
            if (slot < 8) p[slot] = -1.0f;
        }
    }
    if (lane == 0) {
        int32_t* oidx = idx_out + static_cast<size_t>(tok) * top_k;
        float* ow = w_out + static_cast<size_t>(tok) * top_k;
        const float inv_c = (norm_topk && csum > 0.0f) ? (1.0f / csum) : 1.0f;
        for (int k = 0; k < eff_k; ++k) {
            oidx[k] = cidx[k];
            ow[k] = chosen[k] * inv_c;
        }
        for (int k = eff_k; k < top_k; ++k) {
            oidx[k] = -1;
            ow[k] = 0.0f;
        }
    }
}

// Multi-layer GPU FP16 Dense LoRA Step A: z[t, r] = dot(A_f16[r, :], x[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_a_f16_kernel(
    const uint16_t* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R) return;

    const uint16_t* a_row = A + static_cast<size_t>(r) * K;
    const bool lora_aligned =
        ((reinterpret_cast<uintptr_t>(a_row) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
        ((K & 3) == 0);
    const uint4* a8 = reinterpret_cast<const uint4*>(a_row);
    const int k8 = lora_aligned ? (K >> 3) : 0;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int i = lane; i < k8; i += 32) {
        const uint4 w = a8[i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&w.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&w.y);
        const __half2 h2 = *reinterpret_cast<const __half2*>(&w.z);
        const __half2 h3 = *reinterpret_cast<const __half2*>(&w.w);
        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            acc[t] = fmaf(f0.x, xa.x, acc[t]);
            acc[t] = fmaf(f0.y, xa.y, acc[t]);
            acc[t] = fmaf(f1.x, xa.z, acc[t]);
            acc[t] = fmaf(f1.y, xa.w, acc[t]);
            acc[t] = fmaf(f2.x, xb.x, acc[t]);
            acc[t] = fmaf(f2.y, xb.y, acc[t]);
            acc[t] = fmaf(f3.x, xb.z, acc[t]);
            acc[t] = fmaf(f3.y, xb.w, acc[t]);
        }
    }
    for (int k = (k8 << 3) + lane; k < K; k += 32) {
        const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[k]));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + k], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) z[static_cast<size_t>(t) * R + r] = s;
    }
}

// Multi-layer GPU FP16 Dense LoRA Step B: y[t, n] += scale * dot(B_f16[n, :], z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_f16_kernel(
    const uint16_t* __restrict__ B,
    const float* __restrict__ z,
    float* __restrict__ y,
    int N,
    int R,
    float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;

    const uint16_t* brow = B + static_cast<size_t>(n) * R;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int r = lane; r < R; r += 32) {
        const __half h = *reinterpret_cast<const __half*>(&brow[r]);
        const float bw = __half2float(h);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Single-launch Fused MoE rank-2 FP16 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256, 4)
mix_moe_lora_down_r2_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, 2, n_ff]
    const uint16_t* __restrict__ B_exps,  // [n_exp, D, 2]
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    float scale) {
    __shared__ float s_z[2];
    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int e = top_ids[slot];
    if (e < 0) return;

    // Wave 0 computes z[0], z[1] = A[e] @ (silu(gate) * up)
    if (tid < 32) {
        const int lane = tid;
        const float* gate_p = d_gu + static_cast<size_t>(slot) * (2 * n_ff);
        const float* up_p = gate_p + n_ff;
        const uint16_t* a0_p = A_exps + static_cast<size_t>(e) * (2 * n_ff);
        const uint16_t* a1_p = a0_p + n_ff;
        const int n4 = n_ff >> 2;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int i = lane; i < n4; i += 32) {
            const float4 g = reinterpret_cast<const float4*>(gate_p)[i];
            const float4 u = reinterpret_cast<const float4*>(up_p)[i];
            const float h0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            const float h1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            const float h2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
            const float h3 = (g.w / (1.0f + __expf(-g.w))) * u.w;

            const uint2 w0 = reinterpret_cast<const uint2*>(a0_p)[i];
            const float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&w0.x));
            const float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&w0.y));
            acc0 = fmaf(f0a.x, h0, acc0);
            acc0 = fmaf(f0a.y, h1, acc0);
            acc0 = fmaf(f0b.x, h2, acc0);
            acc0 = fmaf(f0b.y, h3, acc0);

            const uint2 w1 = reinterpret_cast<const uint2*>(a1_p)[i];
            const float2 f1a = __half22float2(*reinterpret_cast<const __half2*>(&w1.x));
            const float2 f1b = __half22float2(*reinterpret_cast<const __half2*>(&w1.y));
            acc1 = fmaf(f1a.x, h0, acc1);
            acc1 = fmaf(f1a.y, h1, acc1);
            acc1 = fmaf(f1b.x, h2, acc1);
            acc1 = fmaf(f1b.y, h3, acc1);
        }
        acc0 = wave32_sum_dpp(acc0);
        acc1 = wave32_sum_dpp(acc1);
        if (lane == 0) {
            s_z[0] = acc0 * scale;
            s_z[1] = acc1 * scale;
        }
    }
    mix_lds_barrier();

    const float z0 = s_z[0];
    const float z1 = s_z[1];
    const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_exps + static_cast<size_t>(e) * (2 * D));
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    for (int d = tid; d < D; d += 256) {
        const uint32_t bv = b2[d];
        const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
        out[d] += fmaf(bf.x, z0, bf.y * z1);
    }
}

}  // namespace

}  // namespace strata::kernels
#include "mix_prefill_router_gpu_plan.cuh"
#include "mix_mad1_bm64_split.cuh"
namespace strata::kernels {

void mix_bf16_gemm_small_n_f32(
    const uint16_t* d_w_bf16,
    const float* d_x_f32,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream) {
    if (M <= 0 || N <= 0 || K <= 0 || !d_w_bf16 || !d_x_f32 || !d_y_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (N == 4) {
        hipLaunchKernelGGL(
            mix_bf16_gemm_n4_kernel,
            dim3(static_cast<unsigned>(M)),
            dim3(256),
            0, s,
            d_w_bf16, d_x_f32, d_y_f32, K);
        return;
    }
    hipLaunchKernelGGL(
        mix_bf16_gemm_small_n_kernel,
        dim3(static_cast<unsigned>(M), static_cast<unsigned>(N)),
        dim3(256),
        0, s,
        d_w_bf16, d_x_f32, d_y_f32, N, K);
}

void mix_pf_router_build_plan_gpu(
    const int32_t* d_ridx,
    const float* d_rw,
    int32_t* d_plan_buf,
    int32_t* d_gather,
    int32_t* d_tok_slots,
    float* d_scatter_w,
    int32_t* d_slot_eid,
    Mix1PrefillTask* d_tasks,
    int M_slots,
    int E,
    int top_k,
    int moe_tile,
    void* stream) {
    if (M_slots <= 0 || E <= 0 || moe_tile <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    launch_mix_pf_router_build_plan_gpu(
        d_ridx, d_rw, d_plan_buf, d_gather, d_tok_slots, d_scatter_w, d_slot_eid, d_tasks,
        M_slots, E, top_k, moe_tile, s);
}

void mix_mad1_moe_prefill_wmma_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (n_tasks <= 0 || N_out <= 0 || K <= 0 || (K % kBlockK) != 0 ||
        !d_table || !d_tasks || !d_x_f16 || !d_out_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 63) / 64), static_cast<unsigned>(n_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, nullptr);
}

void mix_mad1_moe_prefill_wmma_dev_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int max_tasks,
    const int32_t* d_n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (max_tasks <= 0 || N_out <= 0 || K <= 0 || (K % kBlockK) != 0 ||
        !d_table || !d_tasks || !d_x_f16 || !d_out_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 63) / 64), static_cast<unsigned>(max_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
}

void mix_mad1_moe_prefill_wmma_bm64_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (n_tasks <= 0 || N_out <= 0 || K <= 0 || (K % kBlockK) != 0 ||
        !d_table || !d_tasks || !d_x_f16 || !d_out_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (mix_bm64_template_split_enabled()) {
        launch_mix_mad1_moe_prefill_wmma_bm64_split(
            d_table, d_tasks, n_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, s, nullptr);
        return;
    }
    const dim3 grid(static_cast<unsigned>((N_out + 63) / 64), static_cast<unsigned>(n_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_bm64_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, nullptr);
}

void mix_mad1_moe_prefill_wmma_bm64_dev_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int max_tasks,
    const int32_t* d_n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (max_tasks <= 0 || N_out <= 0 || K <= 0 || (K % kBlockK) != 0 ||
        !d_table || !d_tasks || !d_x_f16 || !d_out_f32) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (mix_bm64_template_split_enabled()) {
        launch_mix_mad1_moe_prefill_wmma_bm64_split(
            d_table, d_tasks, max_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, s, d_n_tasks);
        return;
    }
    const dim3 grid(static_cast<unsigned>((N_out + 63) / 64), static_cast<unsigned>(max_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_bm64_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
}

void mix_router_topk_sg_f32(
    const float* d_logits,
    const float* d_x,
    const float* d_sgw,
    float* d_sg,
    int32_t* d_idx,
    float* d_w,
    int N,
    int E,
    int D,
    int top_k,
    bool norm_topk,
    void* stream) {
    if (N <= 0 || E <= 0 || E > 256 || D <= 0 || top_k <= 0 || top_k > 16 ||
        !d_logits || !d_x || !d_sgw || !d_sg || !d_idx || !d_w) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_router_topk_sg_kernel,
        dim3(static_cast<unsigned>(N)),
        dim3(32),
        0, s,
        d_logits, d_x, d_sgw, d_sg, d_idx, d_w, E, D, top_k, norm_topk ? 1 : 0);
}

void mix_dense_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_y,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream) {
    if (T <= 0 || R <= 0 || N_out <= 0 || K_in <= 0 || scale == 0.0f) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const dim3 gb(static_cast<unsigned>((N_out + 3) / 4));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<1>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<1>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<2>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<2>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<3>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<3>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<4>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<4>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<5>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<5>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_add_f16_f32(
                    d_A_f16, d_B_f16,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_y + static_cast<size_t>(t) * N_out,
                    1, N_out, R, K_in, scale, stream);
            }
            break;
    }
}

void mix_moe_lora_down_r2_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    float scale,
    void* stream) {
    if (T <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || scale == 0.0f) return;
    const int n_slots = T * top_k;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_r2_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp, n_ff, D, scale);
}

}  // namespace strata::kernels
