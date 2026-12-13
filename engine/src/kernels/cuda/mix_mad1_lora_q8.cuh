// Split part of mix_mad1_gfx1101.cu: PR #28 Multi-LoRA Fused Batch GEMV & Native Q8_0 GPU LoRA kernels.
// Included exclusively by mix_mad1_gfx1101.cu at file scope.

namespace strata::kernels {

namespace {
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_pair_f16_kernel(
    const uint16_t* __restrict__ B1,
    const uint16_t* __restrict__ B2,
    const float* __restrict__ z,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int N1,
    int N2,
    int R,
    float scale1,
    float scale2,
    int blocks1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_first = (bx < blocks1);
    const int n = (is_first ? bx : (bx - blocks1)) * 4 + warp;
    const int N = is_first ? N1 : N2;
    if (n >= N) return;

    const uint16_t* B = is_first ? B1 : B2;
    float* y = is_first ? out1 : out2;
    const float scale = is_first ? scale1 : scale2;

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

// Single-launch Fused MoE general-rank (1 <= R <= 64) FP16 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_down_general_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, R, n_ff]
    const uint16_t* __restrict__ B_exps,  // [n_exp, D, R]
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    int R,
    float scale) {
    __shared__ alignas(16) float s_h[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const float* gate_p = d_gu + static_cast<size_t>(slot) * 2 * n_ff;
    const float* up_p = gate_p + n_ff;
    const uint16_t* A_e = A_exps + static_cast<size_t>(e) * R * n_ff;
    const bool nff_aligned4 = ((n_ff & 3) == 0) && ((reinterpret_cast<uintptr_t>(A_e) & 7u) == 0u);

    // Stage 1: tile silu(gate)*up into s_h[256] so activation is computed once across all R ranks.
    for (int k_base = 0; k_base < n_ff; k_base += 256) {
        const int tile_len = (k_base + 256 <= n_ff) ? 256 : (n_ff - k_base);
        if (tid < tile_len) {
            const float g = gate_p[k_base + tid];
            const float u = up_p[k_base + tid];
            s_h[tid] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            const uint16_t* a_row = A_e + static_cast<size_t>(r) * n_ff + k_base;
            float acc = 0.0f;
            if (tile_len == 256 && nff_aligned4) {
                const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                const float4* h4 = reinterpret_cast<const float4*>(s_h);
                for (int i = lane; i < 64; i += 32) {
                    const uint2 w = a2[i];
                    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float4 hv = h4[i];
                    acc = fmaf(fa.x, hv.x, acc);
                    acc = fmaf(fa.y, hv.y, acc);
                    acc = fmaf(fb.x, hv.z, acc);
                    acc = fmaf(fb.y, hv.w, acc);
                }
            } else {
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                    acc = fmaf(aw, s_h[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_down_tmp[slot, d] += dot(B[e, d, :], s_z[:])
    const uint16_t* B_e = B_exps + static_cast<size_t>(e) * D * R;
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    if ((R & 1) == 0 && ((reinterpret_cast<uintptr_t>(B_e) & 3u) == 0u)) {
        const int r2 = R >> 1;
        for (int d = tid; d < D; d += 256) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_e + static_cast<size_t>(d) * R);
            float sum = 0.0f;
            for (int i = 0; i < r2; ++i) {
                const uint32_t bv = b2[i];
                const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                sum = fmaf(bf.x, s_z[i * 2], sum);
                sum = fmaf(bf.y, s_z[i * 2 + 1], sum);
            }
            out[d] += sum;
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const uint16_t* b_row = B_e + static_cast<size_t>(d) * R;
            float sum = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[d] += sum;
        }
    }
}


}  // namespace

void mix_dense_lora_pair_shared_a_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B1_f16,
    const uint16_t* d_B2_f16,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream) {
    if (T <= 0 || R <= 0 || K_in <= 0 || !d_A_f16 || !d_x || !d_z) return;
    const bool do1 = (d_B1_f16 != nullptr && d_out1 != nullptr && N1_out > 0 && scale1 != 0.0f);
    const bool do2 = (d_B2_f16 != nullptr && d_out2 != nullptr && N2_out > 0 && scale2 != 0.0f);
    if (!do1 && !do2) return;
    if (do1 && !do2) {
        mix_dense_lora_add_f16_f32(d_A_f16, d_B1_f16, d_x, d_z, d_out1, T, N1_out, R, K_in, scale1, stream);
        return;
    }
    if (!do1 && do2) {
        mix_dense_lora_add_f16_f32(d_A_f16, d_B2_f16, d_x, d_z, d_out2, T, N2_out, R, K_in, scale2, stream);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const int blocks1 = (N1_out + 3) / 4;
    const int blocks2 = (N2_out + 3) / 4;
    const dim3 gb(static_cast<unsigned>(blocks1 + blocks2));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<1>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<1>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<2>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<2>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<3>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<3>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<4>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<4>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<5>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<5>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_pair_shared_a_add_f16_f32(
                    d_A_f16, d_B1_f16, d_B2_f16,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out1 + static_cast<size_t>(t) * N1_out,
                    d_out2 + static_cast<size_t>(t) * N2_out,
                    1, N1_out, N2_out, R, K_in, scale1, scale2, stream);
            }
            break;
    }
}

void mix_moe_lora_down_general_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream) {
    if (T <= 0 || top_k <= 0) return;
    const int n_slots = T * top_k;
    if (n_slots <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_f16 || !d_B_exps_f16 || !d_gu || !d_top_ids || !d_down_tmp) return;
    if (R == 2 && (n_ff & 3) == 0) {
        mix_moe_lora_down_r2_add_f16_f32(
            d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp,
            T, top_k, n_ff, D, scale, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_general_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp, n_ff, D, R, scale);
}


namespace {

struct MixLoraBatchParam {
    StrataMixLoraSlotArg slots[kMixLoraBatchMaxSlots];
    int n_slots;
};
static_assert(sizeof(MixLoraBatchParam) <= 1024,
              "MixLoraBatchParam must stay well within 4 KB HIP/CUDA kernel arg limit");

// Shared block-level fused Multi-LoRA GEMV core (256 threads = 8 Wave32s, 256 output rows/block).
// Loads input vector x into __shared__ LDS once per K-tile, skips slots where eff_scale == 0.0f,
// computes z_i = A_i @ x in FP32, and accumulates y += eff_scale_i * B_i @ z_i in FP32 before
// writing back to y_row once.
__device__ __forceinline__ void mix_lora_batch_gemv_block_device(
    const uint16_t* const A_ptrs[kMixLoraBatchMaxSlots],
    const uint16_t* const B_ptrs[kMixLoraBatchMaxSlots],
    const int ranks[kMixLoraBatchMaxSlots],
    const float scales[kMixLoraBatchMaxSlots],
    int n_slots,
    const float* __restrict__ x_row,
    float* __restrict__ y_row,
    int N_out,
    int K_in) {
    constexpr int kTileK = 256;
    constexpr int kMaxSmemZ = 1024;
    __shared__ alignas(16) float s_x[kTileK];
    __shared__ float s_z[kMaxSmemZ];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;

    int z_off[kMixLoraBatchMaxSlots];
    int total_rank = 0;
    for (int si = 0; si < n_slots; ++si) {
        if (scales[si] == 0.0f || !A_ptrs[si] || !B_ptrs[si] || ranks[si] <= 0) {
            z_off[si] = -1;
        } else {
            z_off[si] = total_rank;
            total_rank += ranks[si];
        }
    }
    if (total_rank == 0) return;

    const bool k_aligned4 = ((K_in & 3) == 0);
    float y_acc = 0.0f;

    if (total_rank <= kMaxSmemZ) {
        for (int i = tid; i < total_rank; i += 256) {
            s_z[i] = 0.0f;
        }
        __syncthreads();

        // Stage 1: load each K-tile of x into LDS once and compute z_i = A_i @ x for all active slots.
        for (int k_base = 0; k_base < K_in; k_base += kTileK) {
            const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
            if (tid < tile_len) {
                s_x[tid] = x_row[k_base + tid];
            }
            __syncthreads();

            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint16_t* A_base = A_ptrs[si];
                const bool a_aligned8 = k_aligned4 && ((reinterpret_cast<uintptr_t>(A_base) & 7u) == 0u);

                for (int r = wid; r < R; r += 8) {
                    const uint16_t* a_row = A_base + static_cast<size_t>(r) * K_in + k_base;
                    float dot = 0.0f;
                    if (tile_len == kTileK && a_aligned8) {
                        const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                        const float4* x4 = reinterpret_cast<const float4*>(s_x);
                        for (int i = lane; i < 64; i += 32) {
                            const uint2 w = a2[i];
                            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                            const float4 xv = x4[i];
                            dot = fmaf(fa.x, xv.x, dot);
                            dot = fmaf(fa.y, xv.y, dot);
                            dot = fmaf(fb.x, xv.z, dot);
                            dot = fmaf(fb.y, xv.w, dot);
                        }
                    } else {
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = wave32_sum_dpp(dot);
                    if (lane == 0) {
                        s_z[z0 + r] += dot;
                    }
                }
            }
            __syncthreads();
        }

        // Stage 2: accumulate y += eff_scale_i * (B_i @ z_i) in FP32 across all active slots, then write once.
        if (n < N_out) {
            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint16_t* b_row = B_ptrs[si] + static_cast<size_t>(n) * R;
                float slot_acc = 0.0f;
                if ((R & 1) == 0 && (reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u) {
                    const int r2 = R >> 1;
                    const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b_row);
                    for (int i = 0; i < r2; ++i) {
                        const uint32_t bv = b2[i];
                        const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                        slot_acc = fmaf(bf.x, s_z[z0 + i * 2], slot_acc);
                        slot_acc = fmaf(bf.y, s_z[z0 + i * 2 + 1], slot_acc);
                    }
                } else {
                    for (int r = 0; r < R; ++r) {
                        const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                        slot_acc = fmaf(bw, s_z[z0 + r], slot_acc);
                    }
                }
                y_acc = fmaf(scales[si], slot_acc, y_acc);
            }
            y_row[n] += y_acc;
        }
        return;
    }

    // Fallback when combined rank across slots exceeds kMaxSmemZ: process rank slices into s_z.
    for (int si = 0; si < n_slots; ++si) {
        if (z_off[si] < 0) continue;
        const int R = ranks[si];
        const uint16_t* A_base = A_ptrs[si];
        const uint16_t* B_base = B_ptrs[si];
        const bool a_aligned8 = k_aligned4 && ((reinterpret_cast<uintptr_t>(A_base) & 7u) == 0u);

        for (int r_base = 0; r_base < R; r_base += kMaxSmemZ) {
            const int r_len = (r_base + kMaxSmemZ <= R) ? kMaxSmemZ : (R - r_base);
            for (int i = tid; i < r_len; i += 256) {
                s_z[i] = 0.0f;
            }
            __syncthreads();

            for (int k_base = 0; k_base < K_in; k_base += kTileK) {
                const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
                if (tid < tile_len) {
                    s_x[tid] = x_row[k_base + tid];
                }
                __syncthreads();

                for (int r_loc = wid; r_loc < r_len; r_loc += 8) {
                    const uint16_t* a_row = A_base + static_cast<size_t>(r_base + r_loc) * K_in + k_base;
                    float dot = 0.0f;
                    if (tile_len == kTileK && a_aligned8) {
                        const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                        const float4* x4 = reinterpret_cast<const float4*>(s_x);
                        for (int i = lane; i < 64; i += 32) {
                            const uint2 w = a2[i];
                            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                            const float4 xv = x4[i];
                            dot = fmaf(fa.x, xv.x, dot);
                            dot = fmaf(fa.y, xv.y, dot);
                            dot = fmaf(fb.x, xv.z, dot);
                            dot = fmaf(fb.y, xv.w, dot);
                        }
                    } else {
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = wave32_sum_dpp(dot);
                    if (lane == 0) {
                        s_z[r_loc] += dot;
                    }
                }
                __syncthreads();
            }

            if (n < N_out) {
                const uint16_t* b_row = B_base + static_cast<size_t>(n) * R + r_base;
                float chunk_acc = 0.0f;
                for (int r_loc = 0; r_loc < r_len; ++r_loc) {
                    const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r_loc]));
                    chunk_acc = fmaf(bw, s_z[r_loc], chunk_acc);
                }
                y_acc = fmaf(scales[si], chunk_acc, y_acc);
            }
            __syncthreads();
        }
    }
    if (n < N_out) {
        y_row[n] += y_acc;
    }
}

__global__ void __launch_bounds__(256)
mix_lora_batch_2d_f16_kernel(
    MixLoraBatchParam param,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int N_out,
    int K_in) {
    const int t = static_cast<int>(blockIdx.y);
    const float* x_row = d_x + static_cast<size_t>(t) * K_in;
    float* y_row = d_y + static_cast<size_t>(t) * N_out;

    const uint16_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint16_t* B_ptrs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        A_ptrs[si] = param.slots[si].A_f16;
        B_ptrs[si] = param.slots[si].B_f16;
        ranks[si] = param.slots[si].rank;
        scales[si] = param.slots[si].eff_scale;
    }

    mix_lora_batch_gemv_block_device(
        A_ptrs, B_ptrs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

__global__ void __launch_bounds__(256)
mix_lora_batch_3d_moe_f16_kernel(
    MixLoraBatchParam param,
    const float* __restrict__ d_x,
    const int32_t* __restrict__ d_top_ids,
    float* __restrict__ d_y,
    int top_k,
    int N_out,
    int K_in,
    int broadcast_x) {
    const int eslot = static_cast<int>(blockIdx.y);
    const int e = d_top_ids[eslot];
    if (e < 0) return;

    const int x_idx = broadcast_x ? (eslot / top_k) : eslot;
    const float* x_row = d_x + static_cast<size_t>(x_idx) * K_in;
    float* y_row = d_y + static_cast<size_t>(eslot) * N_out;

    const uint16_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint16_t* B_ptrs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        const StrataMixLoraSlotArg& s = param.slots[si];
        if (s.eff_scale == 0.0f || !s.A_f16 || !s.B_f16 || s.rank <= 0 || (s.n_exp > 0 && e >= s.n_exp)) {
            A_ptrs[si] = nullptr;
            B_ptrs[si] = nullptr;
            ranks[si] = 0;
            scales[si] = 0.0f;
        } else {
            A_ptrs[si] = s.A_f16 + static_cast<size_t>(e) * static_cast<size_t>(s.rank) * static_cast<size_t>(K_in);
            B_ptrs[si] = s.B_f16 + static_cast<size_t>(e) * static_cast<size_t>(N_out) * static_cast<size_t>(s.rank);
            ranks[si] = s.rank;
            scales[si] = s.eff_scale;
        }
    }

    mix_lora_batch_gemv_block_device(
        A_ptrs, B_ptrs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

}  // namespace

void launch_mix_lora_batch_2d_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream) {
    if (!slots || n_slots <= 0 || !d_x || !d_y || T <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(T));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchParam param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_f16 && param.slots[i].B_f16 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_2d_f16_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_y, N_out, K_in);
    }
}

void launch_mix_lora_batch_3d_moe_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x) {
    const int n_eslots = T * top_k;
    if (!slots || n_slots <= 0 || !d_x || !d_top_ids || !d_y || n_eslots <= 0 || top_k <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(n_eslots));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchParam param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_f16 && param.slots[i].B_f16 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_3d_moe_f16_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_top_ids, d_y, top_k, N_out, K_in, broadcast_x ? 1 : 0);
    }
}


namespace {

// Q8_0 block layout: 32 elements per 34-byte block (uint16_t d_f16 at offset 0, int8_t qs[32] at offset 2).
__device__ __forceinline__ float q8_0_load_scale(const uint8_t* __restrict__ bp) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp, sizeof(uint16_t));
    return __half2float(*reinterpret_cast<const __half*>(&d_bits));
}

__device__ __forceinline__ float q8_0_dequant_elem(const uint8_t* __restrict__ base, size_t idx) {
    const uint8_t* bp = base + (idx >> 5) * 34u;
    const float d = q8_0_load_scale(bp);
    const int8_t q = static_cast<int8_t>(bp[2u + (idx & 31u)]);
    return d * static_cast<float>(q);
}

struct MixLoraBatchQ8Param {
    StrataMixLoraQ8SlotArg slots[kMixLoraBatchMaxSlots];
    int n_slots;
};
static_assert(sizeof(MixLoraBatchQ8Param) <= 1024,
              "MixLoraBatchQ8Param must stay well within 4 KB HIP/CUDA kernel arg limit");

__device__ __forceinline__ float mix_lora_batch_q8_wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    return wave32_sum_dpp(v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
#endif
}

// Shared block-level fused Multi-LoRA Q8_0 GEMV core (256 threads = 8 Wave32s, 256 output rows/block).
// Loads input vector x into __shared__ LDS once per K-tile, skips slots where eff_scale == 0.0f,
// computes z_i = A_i_q8 @ x in FP32, and accumulates y += eff_scale_i * B_i_q8 @ z_i in FP32 before
// writing back to y_row once.
__device__ __forceinline__ void mix_lora_batch_q8_0_gemv_block_device(
    const uint8_t* const A_ptrs[kMixLoraBatchMaxSlots],
    const uint8_t* const B_ptrs[kMixLoraBatchMaxSlots],
    const size_t A_elem_offs[kMixLoraBatchMaxSlots],
    const size_t B_elem_offs[kMixLoraBatchMaxSlots],
    const int ranks[kMixLoraBatchMaxSlots],
    const float scales[kMixLoraBatchMaxSlots],
    int n_slots,
    const float* __restrict__ x_row,
    float* __restrict__ y_row,
    int N_out,
    int K_in) {
    constexpr int kTileK = 256;
    constexpr int kMaxSmemZ = 1024;
    __shared__ alignas(16) float s_x[kTileK];
    __shared__ float s_z[kMaxSmemZ];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;

    int z_off[kMixLoraBatchMaxSlots];
    int total_rank = 0;
    for (int si = 0; si < n_slots; ++si) {
        if (scales[si] == 0.0f || !A_ptrs[si] || !B_ptrs[si] || ranks[si] <= 0) {
            z_off[si] = -1;
        } else {
            z_off[si] = total_rank;
            total_rank += ranks[si];
        }
    }
    if (total_rank == 0) return;

    const bool k_aligned32 = ((K_in & 31) == 0);
    const size_t k_blks = static_cast<size_t>(K_in >> 5);
    float y_acc = 0.0f;

    if (total_rank <= kMaxSmemZ) {
        for (int i = tid; i < total_rank; i += 256) {
            s_z[i] = 0.0f;
        }
        __syncthreads();

        // Stage 1: load each K-tile of x into LDS once and compute z_i = A_i_q8 @ x for all active slots.
        for (int k_base = 0; k_base < K_in; k_base += kTileK) {
            const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
            if (tid < tile_len) {
                s_x[tid] = x_row[k_base + tid];
            }
            __syncthreads();

            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint8_t* A_base = A_ptrs[si];
                const size_t a_elem_off = A_elem_offs[si];

                for (int r = wid; r < R; r += 8) {
                    float dot = 0.0f;
                    if (k_aligned32) {
                        const int tile_blks = tile_len >> 5;
                        const uint8_t* a_tile = A_base +
                            ((a_elem_off >> 5) + static_cast<size_t>(r) * k_blks + static_cast<size_t>(k_base >> 5)) * 34u;
                        for (int b = 0; b < tile_blks; ++b) {
                            const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                            dot = fmaf(aw, s_x[(b << 5) + lane], dot);
                        }
                    } else {
                        const size_t row_elem_base =
                            a_elem_off + static_cast<size_t>(r) * static_cast<size_t>(K_in) + static_cast<size_t>(k_base);
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = q8_0_dequant_elem(A_base, row_elem_base + static_cast<size_t>(j));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = mix_lora_batch_q8_wave32_sum(dot);
                    if (lane == 0) {
                        s_z[z0 + r] += dot;
                    }
                }
            }
            __syncthreads();
        }

        // Stage 2: accumulate y += eff_scale_i * (B_i_q8 @ z_i) in FP32 across all active slots, then write once.
        if (n < N_out) {
            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint8_t* B_base = B_ptrs[si];
                const size_t b_elem_off = B_elem_offs[si];
                float slot_acc = 0.0f;
                if ((R & 31) == 0) {
                    const int r_blks = R >> 5;
                    const uint8_t* b_row = B_base +
                        ((b_elem_off >> 5) + static_cast<size_t>(n) * static_cast<size_t>(r_blks)) * 34u;
                    for (int b = 0; b < r_blks; ++b) {
                        const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                        const float d = q8_0_load_scale(bp);
                        float blk_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            blk_acc = fmaf(
                                static_cast<float>(static_cast<int8_t>(bp[2 + i])),
                                s_z[z0 + (b << 5) + i],
                                blk_acc);
                        }
                        slot_acc = fmaf(d, blk_acc, slot_acc);
                    }
                } else {
                    const size_t row_elem_base = b_elem_off + static_cast<size_t>(n) * static_cast<size_t>(R);
                    size_t cur_blk = ~static_cast<size_t>(0);
                    float cur_d = 0.0f;
                    const uint8_t* cur_bp = nullptr;
                    for (int r = 0; r < R; ++r) {
                        const size_t idx = row_elem_base + static_cast<size_t>(r);
                        const size_t blk = idx >> 5;
                        if (blk != cur_blk) {
                            cur_blk = blk;
                            cur_bp = B_base + blk * 34u;
                            cur_d = q8_0_load_scale(cur_bp);
                        }
                        const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                        slot_acc = fmaf(bw, s_z[z0 + r], slot_acc);
                    }
                }
                y_acc = fmaf(scales[si], slot_acc, y_acc);
            }
            y_row[n] += y_acc;
        }
        return;
    }

    // Fallback when combined rank across slots exceeds kMaxSmemZ: process rank slices into s_z.
    for (int si = 0; si < n_slots; ++si) {
        if (z_off[si] < 0) continue;
        const int R = ranks[si];
        const uint8_t* A_base = A_ptrs[si];
        const uint8_t* B_base = B_ptrs[si];
        const size_t a_elem_off = A_elem_offs[si];
        const size_t b_elem_off = B_elem_offs[si];

        for (int r_base = 0; r_base < R; r_base += kMaxSmemZ) {
            const int r_len = (r_base + kMaxSmemZ <= R) ? kMaxSmemZ : (R - r_base);
            for (int i = tid; i < r_len; i += 256) {
                s_z[i] = 0.0f;
            }
            __syncthreads();

            for (int k_base = 0; k_base < K_in; k_base += kTileK) {
                const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
                if (tid < tile_len) {
                    s_x[tid] = x_row[k_base + tid];
                }
                __syncthreads();

                for (int r_loc = wid; r_loc < r_len; r_loc += 8) {
                    const int r = r_base + r_loc;
                    float dot = 0.0f;
                    if (k_aligned32) {
                        const int tile_blks = tile_len >> 5;
                        const uint8_t* a_tile = A_base +
                            ((a_elem_off >> 5) + static_cast<size_t>(r) * k_blks + static_cast<size_t>(k_base >> 5)) * 34u;
                        for (int b = 0; b < tile_blks; ++b) {
                            const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                            dot = fmaf(aw, s_x[(b << 5) + lane], dot);
                        }
                    } else {
                        const size_t row_elem_base =
                            a_elem_off + static_cast<size_t>(r) * static_cast<size_t>(K_in) + static_cast<size_t>(k_base);
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = q8_0_dequant_elem(A_base, row_elem_base + static_cast<size_t>(j));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = mix_lora_batch_q8_wave32_sum(dot);
                    if (lane == 0) {
                        s_z[r_loc] += dot;
                    }
                }
                __syncthreads();
            }

            if (n < N_out) {
                float chunk_acc = 0.0f;
                if ((R & 31) == 0) {
                    const int r_blks = R >> 5;
                    const int b_start = r_base >> 5;
                    const int b_len = r_len >> 5;
                    const uint8_t* b_row = B_base +
                        ((b_elem_off >> 5) + static_cast<size_t>(n) * static_cast<size_t>(r_blks) + static_cast<size_t>(b_start)) * 34u;
                    for (int b = 0; b < b_len; ++b) {
                        const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                        const float d = q8_0_load_scale(bp);
                        float blk_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            blk_acc = fmaf(
                                static_cast<float>(static_cast<int8_t>(bp[2 + i])),
                                s_z[(b << 5) + i],
                                blk_acc);
                        }
                        chunk_acc = fmaf(d, blk_acc, chunk_acc);
                    }
                } else {
                    const size_t row_elem_base =
                        b_elem_off + static_cast<size_t>(n) * static_cast<size_t>(R) + static_cast<size_t>(r_base);
                    size_t cur_blk = ~static_cast<size_t>(0);
                    float cur_d = 0.0f;
                    const uint8_t* cur_bp = nullptr;
                    for (int r_loc = 0; r_loc < r_len; ++r_loc) {
                        const size_t idx = row_elem_base + static_cast<size_t>(r_loc);
                        const size_t blk = idx >> 5;
                        if (blk != cur_blk) {
                            cur_blk = blk;
                            cur_bp = B_base + blk * 34u;
                            cur_d = q8_0_load_scale(cur_bp);
                        }
                        const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                        chunk_acc = fmaf(bw, s_z[r_loc], chunk_acc);
                    }
                }
                y_acc = fmaf(scales[si], chunk_acc, y_acc);
            }
            __syncthreads();
        }
    }
    if (n < N_out) {
        y_row[n] += y_acc;
    }
}

__global__ void __launch_bounds__(256)
mix_lora_batch_2d_q8_0_kernel(
    MixLoraBatchQ8Param param,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int N_out,
    int K_in) {
    const int t = static_cast<int>(blockIdx.y);
    const float* x_row = d_x + static_cast<size_t>(t) * K_in;
    float* y_row = d_y + static_cast<size_t>(t) * N_out;

    const uint8_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint8_t* B_ptrs[kMixLoraBatchMaxSlots];
    size_t A_elem_offs[kMixLoraBatchMaxSlots];
    size_t B_elem_offs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        A_ptrs[si] = static_cast<const uint8_t*>(param.slots[si].A_q8);
        B_ptrs[si] = static_cast<const uint8_t*>(param.slots[si].B_q8);
        A_elem_offs[si] = 0;
        B_elem_offs[si] = 0;
        ranks[si] = param.slots[si].rank;
        scales[si] = param.slots[si].eff_scale;
    }

    mix_lora_batch_q8_0_gemv_block_device(
        A_ptrs, B_ptrs, A_elem_offs, B_elem_offs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

__global__ void __launch_bounds__(256)
mix_lora_batch_3d_moe_q8_0_kernel(
    MixLoraBatchQ8Param param,
    const float* __restrict__ d_x,
    const int32_t* __restrict__ d_top_ids,
    float* __restrict__ d_y,
    int top_k,
    int N_out,
    int K_in,
    int broadcast_x,
    int y_stride,
    int y_col_offset) {
    const int eslot = static_cast<int>(blockIdx.y);
    const int e = d_top_ids[eslot];
    if (e < 0) return;

    const int x_idx = broadcast_x ? (eslot / top_k) : eslot;
    const float* x_row = d_x + static_cast<size_t>(x_idx) * static_cast<size_t>(K_in);
    const int eff_y_stride = (y_stride > 0) ? y_stride : N_out;
    float* y_row = d_y + static_cast<size_t>(eslot) * static_cast<size_t>(eff_y_stride) + y_col_offset;

    const uint8_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint8_t* B_ptrs[kMixLoraBatchMaxSlots];
    size_t A_elem_offs[kMixLoraBatchMaxSlots];
    size_t B_elem_offs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        const StrataMixLoraQ8SlotArg& s = param.slots[si];
        if (s.eff_scale == 0.0f || !s.A_q8 || !s.B_q8 || s.rank <= 0 || (s.n_exp > 0 && e >= s.n_exp)) {
            A_ptrs[si] = nullptr;
            B_ptrs[si] = nullptr;
            A_elem_offs[si] = 0;
            B_elem_offs[si] = 0;
            ranks[si] = 0;
            scales[si] = 0.0f;
        } else {
            A_ptrs[si] = static_cast<const uint8_t*>(s.A_q8);
            B_ptrs[si] = static_cast<const uint8_t*>(s.B_q8);
            A_elem_offs[si] = static_cast<size_t>(e) * static_cast<size_t>(s.rank) * static_cast<size_t>(K_in);
            B_elem_offs[si] = static_cast<size_t>(e) * static_cast<size_t>(N_out) * static_cast<size_t>(s.rank);
            ranks[si] = s.rank;
            scales[si] = s.eff_scale;
        }
    }

    mix_lora_batch_q8_0_gemv_block_device(
        A_ptrs, B_ptrs, A_elem_offs, B_elem_offs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

// Native Q8_0 Dense LoRA Stage 1: z[t, r] = dot(dequant_q8(A[r, :]), x[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_a_q8_0_kernel(
    const uint8_t* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R) return;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((K & 31) == 0) {
        const int n_blk = K >> 5;
        const uint8_t* a_row = A + static_cast<size_t>(r) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = a_row + static_cast<size_t>(b) * 34u;
            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(r) * K;
        for (int k = lane; k < K; k += 32) {
            const float aw = q8_0_dequant_elem(A, row_base + static_cast<size_t>(k));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + k], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) z[static_cast<size_t>(t) * R + r] = s;
    }
}

// Native Q8_0 Dense LoRA Stage 2: out[t, n] += scale * dot(dequant_q8(B[n, :]), z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_q8_0_kernel(
    const uint8_t* __restrict__ B,
    const float* __restrict__ z,
    float* __restrict__ out,
    int N,
    int R,
    float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((R & 31) == 0) {
        const int n_blk = R >> 5;
        const uint8_t* b_row = B + static_cast<size_t>(n) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
            const float bw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(n) * R;
        for (int r = lane; r < R; r += 32) {
            const float bw = q8_0_dequant_elem(B, row_base + static_cast<size_t>(r));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Fused Stage-2 for paired Q8_0 dense LoRAs sharing the same z[T, R]:
//   blocks [0, blocks1):          out1[t, n] += scale1 * dot(dequant_q8(B1[n, :]), z[t, :])
//   blocks [blocks1, blocks1+b2): out2[t, n] += scale2 * dot(dequant_q8(B2[n, :]), z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_pair_q8_0_kernel(
    const uint8_t* __restrict__ B1,
    const uint8_t* __restrict__ B2,
    const float* __restrict__ z,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int N1,
    int N2,
    int R,
    float scale1,
    float scale2,
    int blocks1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_first = (bx < blocks1);
    const int n = (is_first ? bx : (bx - blocks1)) * 4 + warp;
    const int N = is_first ? N1 : N2;
    if (n >= N) return;

    const uint8_t* B = is_first ? B1 : B2;
    float* out = is_first ? out1 : out2;
    const float scale = is_first ? scale1 : scale2;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((R & 31) == 0) {
        const int n_blk = R >> 5;
        const uint8_t* b_row = B + static_cast<size_t>(n) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
            const float bw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(n) * R;
        for (int r = lane; r < R; r += 32) {
            const float bw = q8_0_dequant_elem(B, row_base + static_cast<size_t>(r));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Single-launch Fused MoE gate/up FP16 LoRA add (1 <= R <= 64) into d_gu[slot, (is_up ? n_ff : 0) .. +n_ff-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_gate_up_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, R, D]
    const uint16_t* __restrict__ B_exps,  // [n_exp, n_ff, R]
    const float* __restrict__ d_x,        // [T, D]
    const int32_t* __restrict__ top_ids,  // [T * top_k]
    float* __restrict__ d_gu,             // [T * top_k, 2 * n_ff]
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    int is_up) {
    __shared__ alignas(16) float s_x[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const int t = slot / top_k;
    const float* x_p = d_x + static_cast<size_t>(t) * D;
    const uint16_t* A_e = A_exps + static_cast<size_t>(e) * static_cast<size_t>(R) * D;
    const bool a_aligned8 = ((D & 3) == 0) && ((reinterpret_cast<uintptr_t>(A_e) & 7u) == 0u);

    // Stage 1: tile x[t, :] into s_x[256] once across all R ranks.
    for (int k_base = 0; k_base < D; k_base += 256) {
        const int tile_len = (k_base + 256 <= D) ? 256 : (D - k_base);
        if (tid < tile_len) {
            s_x[tid] = x_p[k_base + tid];
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            const uint16_t* a_row = A_e + static_cast<size_t>(r) * D + k_base;
            float acc = 0.0f;
            if (tile_len == 256 && a_aligned8) {
                const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                const float4* x4 = reinterpret_cast<const float4*>(s_x);
                for (int i = lane; i < 64; i += 32) {
                    const uint2 w = a2[i];
                    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float4 xv = x4[i];
                    acc = fmaf(fa.x, xv.x, acc);
                    acc = fmaf(fa.y, xv.y, acc);
                    acc = fmaf(fb.x, xv.z, acc);
                    acc = fmaf(fb.y, xv.w, acc);
                }
            } else {
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                    acc = fmaf(aw, s_x[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_gu[slot, (is_up ? n_ff : 0) + j] += dot(B[e, j, :], s_z[:])
    const uint16_t* B_e = B_exps + static_cast<size_t>(e) * static_cast<size_t>(n_ff) * R;
    float* out = d_gu + static_cast<size_t>(slot) * 2 * n_ff + (is_up ? n_ff : 0);
    if ((R & 1) == 0 && (reinterpret_cast<uintptr_t>(B_e) & 3u) == 0u) {
        const int r2 = R >> 1;
        for (int j = tid; j < n_ff; j += 256) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_e + static_cast<size_t>(j) * R);
            float sum = 0.0f;
            for (int i = 0; i < r2; ++i) {
                const uint32_t bv = b2[i];
                const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                sum = fmaf(bf.x, s_z[i * 2], sum);
                sum = fmaf(bf.y, s_z[i * 2 + 1], sum);
            }
            out[j] += sum;
        }
    } else {
        for (int j = tid; j < n_ff; j += 256) {
            const uint16_t* b_row = B_e + static_cast<size_t>(j) * R;
            float sum = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[j] += sum;
        }
    }
}

// Single-launch Fused MoE gate/up native Q8_0 LoRA add (1 <= R <= 64) into d_gu[slot, (is_up ? n_ff : 0) .. +n_ff-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_gate_up_add_q8_0_kernel(
    const uint8_t* __restrict__ A_exps,   // [n_exp, R, D] Q8_0
    const uint8_t* __restrict__ B_exps,   // [n_exp, n_ff, R] Q8_0
    const float* __restrict__ d_x,        // [T, D]
    const int32_t* __restrict__ top_ids,  // [T * top_k]
    float* __restrict__ d_gu,             // [T * top_k, 2 * n_ff]
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    int is_up) {
    __shared__ alignas(16) float s_x[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const int t = slot / top_k;
    const float* x_p = d_x + static_cast<size_t>(t) * D;
    const bool d_aligned32 = ((D & 31) == 0);
    const size_t d_blks = static_cast<size_t>(D >> 5);

    // Stage 1: tile x[t, :] into s_x[256] once across all R ranks.
    for (int k_base = 0; k_base < D; k_base += 256) {
        const int tile_len = (k_base + 256 <= D) ? 256 : (D - k_base);
        if (tid < tile_len) {
            s_x[tid] = x_p[k_base + tid];
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            float acc = 0.0f;
            if (d_aligned32) {
                const int tile_blks = tile_len >> 5;
                const uint8_t* a_tile = A_exps +
                    ((static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * d_blks +
                     static_cast<size_t>(k_base >> 5)) * 34u;
                for (int b = 0; b < tile_blks; ++b) {
                    const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                    const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                    acc = fmaf(aw, s_x[(b << 5) + lane], acc);
                }
            } else {
                const size_t row_elem_base =
                    (static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * D +
                    static_cast<size_t>(k_base);
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = q8_0_dequant_elem(A_exps, row_elem_base + static_cast<size_t>(j));
                    acc = fmaf(aw, s_x[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_gu[slot, (is_up ? n_ff : 0) + j] += dot(dequant_q8(B[e, j, :]), s_z[:])
    float* out = d_gu + static_cast<size_t>(slot) * 2 * n_ff + (is_up ? n_ff : 0);
    if ((R & 31) == 0) {
        const int r_blks = R >> 5;
        const size_t exp_row_base = static_cast<size_t>(e) * n_ff;
        for (int j = tid; j < n_ff; j += 256) {
            const uint8_t* b_row = B_exps + (exp_row_base + static_cast<size_t>(j)) * static_cast<size_t>(r_blks) * 34u;
            float sum = 0.0f;
            for (int b = 0; b < r_blks; ++b) {
                const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                const float d = q8_0_load_scale(bp);
                float blk_acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    blk_acc = fmaf(static_cast<float>(static_cast<int8_t>(bp[2 + i])), s_z[(b << 5) + i], blk_acc);
                }
                sum = fmaf(d, blk_acc, sum);
            }
            out[j] += sum;
        }
    } else {
        const size_t exp_elem_base = static_cast<size_t>(e) * static_cast<size_t>(n_ff) * R;
        for (int j = tid; j < n_ff; j += 256) {
            const size_t row_elem_base = exp_elem_base + static_cast<size_t>(j) * R;
            float sum = 0.0f;
            size_t cur_blk = ~static_cast<size_t>(0);
            float cur_d = 0.0f;
            const uint8_t* cur_bp = nullptr;
            for (int r = 0; r < R; ++r) {
                const size_t idx = row_elem_base + static_cast<size_t>(r);
                const size_t blk = idx >> 5;
                if (blk != cur_blk) {
                    cur_blk = blk;
                    cur_bp = B_exps + blk * 34u;
                    cur_d = q8_0_load_scale(cur_bp);
                }
                const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[j] += sum;
        }
    }
}

// Single-launch Fused MoE general-rank (1 <= R <= 64) native Q8_0 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_down_general_add_q8_0_kernel(
    const uint8_t* __restrict__ A_exps,   // [n_exp, R, n_ff] Q8_0
    const uint8_t* __restrict__ B_exps,   // [n_exp, D, R] Q8_0
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    int R,
    float scale) {
    __shared__ alignas(16) float s_h[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const float* gate_p = d_gu + static_cast<size_t>(slot) * 2 * n_ff;
    const float* up_p = gate_p + n_ff;
    const bool nff_aligned32 = ((n_ff & 31) == 0);
    const size_t nff_blks = static_cast<size_t>(n_ff >> 5);

    // Stage 1: tile silu(gate)*up into s_h[256] so activation is computed once across all R ranks.
    for (int k_base = 0; k_base < n_ff; k_base += 256) {
        const int tile_len = (k_base + 256 <= n_ff) ? 256 : (n_ff - k_base);
        if (tid < tile_len) {
            const float g = gate_p[k_base + tid];
            const float u = up_p[k_base + tid];
            s_h[tid] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            float acc = 0.0f;
            if (nff_aligned32) {
                const int tile_blks = tile_len >> 5;
                const uint8_t* a_tile = A_exps +
                    ((static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * nff_blks +
                     static_cast<size_t>(k_base >> 5)) * 34u;
                for (int b = 0; b < tile_blks; ++b) {
                    const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                    const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                    acc = fmaf(aw, s_h[(b << 5) + lane], acc);
                }
            } else {
                const size_t row_elem_base =
                    (static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * n_ff +
                    static_cast<size_t>(k_base);
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = q8_0_dequant_elem(A_exps, row_elem_base + static_cast<size_t>(j));
                    acc = fmaf(aw, s_h[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_down_tmp[slot, d] += dot(dequant_q8(B[e, d, :]), s_z[:])
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    if ((R & 31) == 0) {
        const int r_blks = R >> 5;
        const size_t exp_row_base = static_cast<size_t>(e) * D;
        for (int d = tid; d < D; d += 256) {
            const uint8_t* b_row = B_exps + (exp_row_base + static_cast<size_t>(d)) * static_cast<size_t>(r_blks) * 34u;
            float sum = 0.0f;
            for (int b = 0; b < r_blks; ++b) {
                const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                const float sc = q8_0_load_scale(bp);
                float blk_acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    blk_acc = fmaf(static_cast<float>(static_cast<int8_t>(bp[2 + i])), s_z[(b << 5) + i], blk_acc);
                }
                sum = fmaf(sc, blk_acc, sum);
            }
            out[d] += sum;
        }
    } else {
        const size_t exp_elem_base = static_cast<size_t>(e) * static_cast<size_t>(D) * R;
        for (int d = tid; d < D; d += 256) {
            const size_t row_elem_base = exp_elem_base + static_cast<size_t>(d) * R;
            float sum = 0.0f;
            size_t cur_blk = ~static_cast<size_t>(0);
            float cur_d = 0.0f;
            const uint8_t* cur_bp = nullptr;
            for (int r = 0; r < R; ++r) {
                const size_t idx = row_elem_base + static_cast<size_t>(r);
                const size_t blk = idx >> 5;
                if (blk != cur_blk) {
                    cur_blk = blk;
                    cur_bp = B_exps + blk * 34u;
                    cur_d = q8_0_load_scale(cur_bp);
                }
                const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[d] += sum;
        }
    }
}

}  // namespace

void launch_mix_lora_batch_2d_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream) {
    if (!slots || n_slots <= 0 || !d_x || !d_y || T <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(T));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchQ8Param param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_q8 && param.slots[i].B_q8 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_2d_q8_0_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_y, N_out, K_in);
    }
}

void launch_mix_lora_batch_3d_moe_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x,
    int y_stride,
    int y_col_offset) {
    const int n_eslots = T * top_k;
    if (!slots || n_slots <= 0 || !d_x || !d_top_ids || !d_y ||
        T <= 0 || top_k <= 0 || n_eslots <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(n_eslots));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchQ8Param param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_q8 && param.slots[i].B_q8 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_3d_moe_q8_0_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_top_ids, d_y, top_k, N_out, K_in,
            broadcast_x ? 1 : 0, y_stride, y_col_offset);
    }
}

void mix_dense_lora_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B_q8,
    const float* d_x,
    float* d_z,
    float* d_out,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream) {
    if (T <= 0 || N_out <= 0 || R <= 0 || K_in <= 0 || scale == 0.0f) return;
    if (!d_A_q8 || !d_B_q8 || !d_x || !d_z || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const dim3 gb(static_cast<unsigned>((N_out + 3) / 4));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<1>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<1>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<2>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<2>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<3>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<3>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<4>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<4>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<5>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<5>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_add_q8_0_f32(
                    d_A_q8, d_B_q8,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out + static_cast<size_t>(t) * N_out,
                    1, N_out, R, K_in, scale, stream);
            }
            break;
    }
}

void mix_dense_lora_pair_shared_a_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B1_q8,
    const uint8_t* d_B2_q8,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream) {
    if (T <= 0 || R <= 0 || K_in <= 0 || !d_A_q8 || !d_x || !d_z) return;
    const bool do1 = (d_B1_q8 != nullptr && d_out1 != nullptr && N1_out > 0 && scale1 != 0.0f);
    const bool do2 = (d_B2_q8 != nullptr && d_out2 != nullptr && N2_out > 0 && scale2 != 0.0f);
    if (!do1 && !do2) return;
    if (do1 && !do2) {
        mix_dense_lora_add_q8_0_f32(d_A_q8, d_B1_q8, d_x, d_z, d_out1, T, N1_out, R, K_in, scale1, stream);
        return;
    }
    if (!do1 && do2) {
        mix_dense_lora_add_q8_0_f32(d_A_q8, d_B2_q8, d_x, d_z, d_out2, T, N2_out, R, K_in, scale2, stream);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const int blocks1 = (N1_out + 3) / 4;
    const int blocks2 = (N2_out + 3) / 4;
    const dim3 gb(static_cast<unsigned>(blocks1 + blocks2));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<1>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<1>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<2>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<2>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<3>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<3>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<4>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<4>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<5>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<5>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_pair_shared_a_add_q8_0_f32(
                    d_A_q8, d_B1_q8, d_B2_q8,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out1 + static_cast<size_t>(t) * N1_out,
                    d_out2 + static_cast<size_t>(t) * N2_out,
                    1, N1_out, N2_out, R, K_in, scale1, scale2, stream);
            }
            break;
    }
}

void mix_moe_lora_gate_up_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_f16 || !d_B_exps_f16 || !d_x || !d_top_ids || !d_gu) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_gate_up_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_x, d_top_ids, d_gu, top_k, n_ff, D, R, scale, is_up ? 1 : 0);
}

void mix_moe_lora_gate_up_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_q8 || !d_B_exps_q8 || !d_x || !d_top_ids || !d_gu) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_gate_up_add_q8_0_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_q8, d_B_exps_q8, d_x, d_top_ids, d_gu, top_k, n_ff, D, R, scale, is_up ? 1 : 0);
}

void mix_moe_lora_down_general_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_q8 || !d_B_exps_q8 || !d_gu || !d_top_ids || !d_down_tmp) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_general_add_q8_0_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_q8, d_B_exps_q8, d_gu, d_top_ids, d_down_tmp, n_ff, D, R, scale);
}


}  // namespace strata::kernels
