// SPDX-License-Identifier: MIT
// engine/src/plamo3/plamo3_gfx1101_kernels.hip
// RDNA3 (gfx1101 / RX 7800 XT) Wave32 kernels for PLaMo 3 Translate.
// Hard invariants: Wave32 (-mno-wavefrontsize64), LDS <= 32,768 B, 0 B scratch,
// FP32 accumulation (ΔKLD <= 0.005).
#include "plamo3_gfx1101_kernels.hpp"

#include <hip/hip_runtime.h>

namespace strata::plamo3::kernels {
namespace {

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ __launch_bounds__(256, 2)
void plamo3_sandwich_rmsnorm_residual_kernel(
    float* __restrict__ residual,
    const float* __restrict__ sublayer,
    const float* __restrict__ post_w,
    const float* __restrict__ next_pre_w,
    float* __restrict__ next_norm_out,
    int32_t H, float eps, float post_offset, float next_pre_offset) {
    __shared__ float s_wave[8];       // 256 / 32 = 8 waves (32 B LDS)
    __shared__ float s_wave_next[8];  // Separate buffer avoids WAR race (64 B total LDS)
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t wave = tid >> 5;

    float sq = 0.0f;
    for (int32_t i = tid; i < H; i += 256) {
        const float x = sublayer[i];
        sq = fmaf(x, x, sq);
    }
    sq = wave32_sum(sq);
    if (lane == 0) s_wave[wave] = sq;
    __syncthreads();

    float total_sq = (lane < 8) ? s_wave[lane] : 0.0f;
    total_sq = wave32_sum(total_sq);
    const float inv_rms_post = rsqrtf(total_sq / static_cast<float>(H) + eps);

    float next_sq = 0.0f;
    for (int32_t i = tid; i < H; i += 256) {
        const float r = residual[i] + sublayer[i] * inv_rms_post * (post_offset + post_w[i]);
        residual[i] = r;
        next_sq = fmaf(r, r, next_sq);
    }

    if (next_pre_w != nullptr && next_norm_out != nullptr) {
        next_sq = wave32_sum(next_sq);
        if (lane == 0) s_wave_next[wave] = next_sq;
        __syncthreads();
        float total_next = (lane < 8) ? s_wave_next[lane] : 0.0f;
        total_next = wave32_sum(total_next);
        const float inv_rms_next = rsqrtf(total_next / static_cast<float>(H) + eps);
        for (int32_t i = tid; i < H; i += 256) {
            next_norm_out[i] = residual[i] * inv_rms_next * (next_pre_offset + next_pre_w[i]);
        }
    }
}

// One Wave32 (32 threads) per head (head_dim == 128 => 4 elems/lane, 0 B LDS, 0 B scratch).
// Applies weighted QK-Norm, NeoX half-split RoPE to Q, and stores normalized pre-RoPE K
// and unnormalized V into the SWA/Full KV cache slot.
__global__ __launch_bounds__(32, 8)
void plamo3_fused_qknorm_rope_kvstore_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim,
    int32_t kv_slot, float eps, float qk_offset) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t half = head_dim >> 1;  // 64 for head_dim = 128

    if (b < n_head) {
        float* q = qkv + b * head_dim;
        float sq = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const float v = q[d];
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);

        for (int32_t i = lane; i < half; i += 32) {
            const float x1 = q[i] * inv_rms * (qk_offset + q_norm_w[i]);
            const float x2 = q[i + half] * inv_rms * (qk_offset + q_norm_w[i + half]);
            const float c = cos_row[i];
            const float s = sin_row[i];
            q[i] = fmaf(x1, c, -x2 * s);
            q[i + half] = fmaf(x2, c, x1 * s);
        }
    } else if (b < n_head + n_head_kv) {
        const int32_t kvh = b - n_head;
        const float* k_in = qkv + (n_head + kvh) * head_dim;
        const float* v_in = qkv + (n_head + n_head_kv + kvh) * head_dim;
        float* k_dst = k_cache + (static_cast<int64_t>(kv_slot) * n_head_kv + kvh) * head_dim;
        float* v_dst = v_cache + (static_cast<int64_t>(kv_slot) * n_head_kv + kvh) * head_dim;

        float sq = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const float v = k_in[d];
            sq = fmaf(v, v, sq);
        }
        sq = wave32_sum(sq);
        const float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);

        for (int32_t d = lane; d < head_dim; d += 32) {
            // Store normalized pre-RoPE K and unnormalized V (PLaMo 3 contract)
            k_dst[d] = k_in[d] * inv_rms * (qk_offset + k_norm_w[d]);
            v_dst[d] = v_in[d];
        }
    }
}

__global__ __launch_bounds__(256, 4)
void plamo3_fused_swiglu_packed_kernel(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int32_t intermediate_size) {
    const int32_t idx = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < intermediate_size) {
        const float g = gate_up[idx];
        const float u = gate_up[idx + intermediate_size];
        out[idx] = (g / (1.0f + expf(-g))) * u;
    }
}

}  // namespace

void launch_plamo3_sandwich_rmsnorm_residual_gfx1101(
    float* d_residual, const float* d_sublayer, const float* d_post_w,
    const float* d_next_pre_w, float* d_next_norm_out,
    int32_t hidden_size, float eps, float post_offset, float next_pre_offset,
    void* stream) {
    hipLaunchKernelGGL(
        plamo3_sandwich_rmsnorm_residual_kernel, dim3(1), dim3(256), 0,
        static_cast<hipStream_t>(stream),
        d_residual, d_sublayer, d_post_w, d_next_pre_w, d_next_norm_out,
        hidden_size, eps, post_offset, next_pre_offset);
}

void launch_plamo3_fused_qknorm_rope_kvstore_gfx1101(
    float* d_qkv, const float* d_q_norm_w, const float* d_k_norm_w,
    const float* d_cos_row, const float* d_sin_row,
    float* d_k_cache, float* d_v_cache,
    int32_t n_head, int32_t n_head_kv, int32_t head_dim,
    int32_t kv_slot, float eps, float qk_offset, void* stream) {
    const uint32_t blocks = static_cast<uint32_t>(n_head + n_head_kv);
    hipLaunchKernelGGL(
        plamo3_fused_qknorm_rope_kvstore_kernel, dim3(blocks), dim3(32), 0,
        static_cast<hipStream_t>(stream),
        d_qkv, d_q_norm_w, d_k_norm_w, d_cos_row, d_sin_row,
        d_k_cache, d_v_cache, n_head, n_head_kv, head_dim,
        kv_slot, eps, qk_offset);
}

void launch_plamo3_fused_swiglu_packed_gfx1101(
    const float* d_gate_up, float* d_out, int32_t intermediate_size, void* stream) {
    const uint32_t blocks = static_cast<uint32_t>((intermediate_size + 255) / 256);
    hipLaunchKernelGGL(
        plamo3_fused_swiglu_packed_kernel, dim3(blocks), dim3(256), 0,
        static_cast<hipStream_t>(stream),
        d_gate_up, d_out, intermediate_size);
}

}  // namespace strata::plamo3::kernels
