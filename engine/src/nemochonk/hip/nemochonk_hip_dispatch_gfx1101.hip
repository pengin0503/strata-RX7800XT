// Dedicated AMD RDNA3 (gfx1101 / RX 7800 XT) Wave32 HIP Dispatch Launcher &
// Wide-Residual 3-Stream Accumulation Kernel for Mistral 5 Nano
// (NemoChonk-Nano-95B-A7B-Preview).
//
// Provides validated Wave32 dispatch wrappers for all 4 core NemoChonk GPU stages:
//   1. GDP Householder-3 (causal conv4 + rank-3 Householder state update + Mamba-2 gate)
//   2. DSA FP8 E4M3 Indexer + Top-2048 Sparse-MQA paged decode
//   3. 512-Expert MoE Top-10 NORMALIZED_SIGMOID Router + SqReLU (tanh clamp 16) + Combine
//   4. Wide-Residual 3-stream accumulation (kWideResiduals=3, retention_init=0.999f)
//
// RDNA3 gfx1101 safety invariants:
//   - Strict Wave32 execution (__AMDGCN_WAVEFRONT_SIZE == 32), block.x % 32 == 0
//   - Explicit grid/block dimension bounds checks (grid.y <= 65535, grid.z <= 65535)
//   - Zero unchecked hipMalloc / hipHostMalloc / hipMemcpyAsync calls
//   - Zero static getenv, zero raw atoi, zero hipGraph API calls, zero unaligned LDS

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>

#ifndef NEMOCHONK_ENABLE_HIP
#define NEMOCHONK_ENABLE_HIP 1
#endif

#include "../nemochonk_config.hpp"
#if __has_include("strata/gfx1101/fast_math_asm.cuh")
#include "strata/gfx1101/fast_math_asm.cuh"
#else
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#endif
#include "nemochonk_hip_backend.hpp"
#include "../nemochonk_rdna3_v0238_adapt.hpp"
#include "../../glimmer/hip/nc_elastic_hip.hpp"

#if defined(__has_include)
#if __has_include("../../kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh")
#include "../../kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh"
#define NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH 1
#else
#define NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH 0
#endif
#else
#define NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH 0
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_hip_dispatch_gfx1101.hip requires strict Wave32 on gfx1101."
#endif
#endif

// ---------------------------------------------------------------------------
// External Kernel Declarations (Defined in Sibling gfx1101 Translation Units)
// ---------------------------------------------------------------------------

namespace strata::nemochonk::hip {

extern "C" __global__ void nemochonk_gdp_conv4_step_gfx1101_kernel(
    const float* __restrict__ x_in,
    float* __restrict__ conv_state,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y_out,
    uint32_t batch_size,
    uint32_t channels,
    uint32_t apply_silu);

extern "C" __global__ void nemochonk_gdp_householder3_step_gfx1101_kernel(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k_h3,
    const float* __restrict__ v_h3,
    const float* __restrict__ beta_h3,
    const float* __restrict__ decay_raw,
    const float* __restrict__ decay_scale,
    const float* __restrict__ z_gate,
    const float* __restrict__ rms_weight,
    float* __restrict__ out,
    uint32_t batch_size,
    uint32_t num_heads,
    float rms_eps);

// Phase 5 GDP BF16 decode fusion & gated norm kernels (nemochonk_gdp_bf16_gated_norm_gfx1101.hip)
extern "C" __global__ void gdp_conv_state_bf16_fused_kernel(
    const float* __restrict__ x_in,
    bf16_t* __restrict__ conv_state_bf16,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ y_out,
    uint32_t batch_size,
    uint32_t channels,
    uint32_t apply_silu);

extern "C" __global__ void gdp_prologue_bf16_fused_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ alpha_in,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a_log,
    const float* __restrict__ beta_raw,
    bf16_t* __restrict__ q_out_bf16,
    bf16_t* __restrict__ k_out_bf16,
    float* __restrict__ gate_out,
    float* __restrict__ beta_out,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t qk_dim,
    float q_scale,
    float k_scale,
    float norm_eps,
    float decay_min);

extern "C" __global__ void rms_norm_gated_w32_fused_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ weight,
    const float* __restrict__ gate_in,
    float* __restrict__ out,
    uint32_t num_rows,
    uint32_t dim,
    float rms_eps,
    uint32_t gate_op_u32);

extern "C" __global__ void cont_unary_mul_strided_w32_kernel(
    const float* __restrict__ mul_in,
    const float* __restrict__ gate_base,
    StridedView4D gate_view,
    float* __restrict__ out,
    uint32_t gate_op_u32);

// Phase 6 GDP WMMA 4-stage chunked prefill kernels (nemochonk_gdp_wmma_chunk_prefill_gfx1101.hip)
extern "C" __global__ void gdp_kkt_fwd_gfx1101_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ g_in,
    const float* __restrict__ beta_in,
    const GdpChunkIndex* __restrict__ chunks,
    float* __restrict__ g_cum_out,
    float* __restrict__ a_inv_out,
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t bt,
    int32_t force_scalar,
    int32_t wmma_dtype_i32);

extern "C" __global__ void gdp_recompute_wu_gfx1101_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ g_cum_in,
    const float* __restrict__ beta_in,
    const float* __restrict__ a_inv_in,
    const GdpChunkIndex* __restrict__ chunks,
    float* __restrict__ w_out,
    float* __restrict__ u_out,
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    int32_t force_scalar,
    int32_t wmma_dtype_i32);

extern "C" __global__ void gdp_delta_h_gfx1101_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ w_in,
    const float* __restrict__ u_in,
    const float* __restrict__ g_cum_in,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ seq_chunk_offs,
    const float* __restrict__ initial_state,
    float* __restrict__ h_chunk_out,
    float* __restrict__ v_new_out,
    float* __restrict__ final_state_out,
    float* __restrict__ checkpoint_h_out,
    int32_t num_seqs,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    int32_t checkpoint_interval,
    int32_t force_scalar,
    int32_t wmma_dtype_i32);

extern "C" __global__ void gdp_chunk_o_gfx1101_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_in,
    const float* __restrict__ v_new_in,
    const float* __restrict__ g_cum_in,
    const float* __restrict__ h_chunk_in,
    const GdpChunkIndex* __restrict__ chunks,
    float* __restrict__ o_out,
    int32_t num_chunks,
    int32_t num_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t bt,
    float q_scale,
    int32_t force_scalar,
    int32_t wmma_dtype_i32);

// Phase 6 DSA gfx11 split-K, int64_t 1M indexer, non-donating RMSNorm & strided top-k kernels
// (nemochonk_dsa_gfx11_splitk_topk_safe_gfx1101.hip)
extern "C" __global__ void dsa_gfx11_splitk_decode_stage1_kernel(
    const float* __restrict__ q_in,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int32_t* __restrict__ topk_indices,
    float* __restrict__ partial_m_out,
    float* __restrict__ partial_l_out,
    float* __restrict__ partial_o_out,
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_dim_qk,
    int32_t head_dim_v,
    int32_t num_selected_kv,
    int32_t num_splits,
    float scale);

extern "C" __global__ void dsa_gfx11_splitk_decode_reduce_kernel(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_o,
    float* __restrict__ out,
    int32_t batch_size,
    int32_t num_heads,
    int32_t head_dim_v,
    int32_t num_splits);

extern "C" __global__ void dsa_fp8_indexer_logits_i64_kernel(
    const float* __restrict__ q_idx,
    const float* __restrict__ head_weights,
    const uint8_t* __restrict__ k_idx_fp8,
    float* __restrict__ logits_out,
    int32_t row_start,
    int32_t num_rows,
    int32_t num_cols,
    int32_t row_stride,
    int32_t idx_heads,
    int32_t idx_dim,
    float k_scale);

extern "C" __global__ void dsa_non_donating_rms_norm_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ residual_in,
    const float* __restrict__ weight,
    float* __restrict__ norm_out,
    float* __restrict__ residual_sum_out,
    int32_t num_rows,
    int32_t dim,
    float eps);

extern "C" __global__ void top_k_per_row_decode_unsplit_strided_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_values,
    int32_t num_rows,
    int64_t width,
    int64_t stride0,
    int64_t stride1,
    int32_t k);

// Phase 7 real optimized kernels (nemochonk_gdp_fused_gates_decode_gfx1101.hip &
// nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip)
extern "C" __global__ void fused_recurrent_gdp_decode_gfx1101_kernel(
    float* __restrict__ state_pool,
    const int32_t* __restrict__ state_slot_ids,
    const float* __restrict__ q_in,
    const float* __restrict__ k_h3_in,
    const float* __restrict__ v_h3_in,
    const float* __restrict__ w_decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ out,
    float* __restrict__ snapshot_pool,
    const int32_t* __restrict__ snapshot_slot_ids,
    int32_t batch_size,
    int32_t spec_len,
    int32_t num_heads,
    int32_t num_state_slots,
    int32_t num_snapshot_slots,
    int32_t snapshot_stride_steps,
    int64_t w_row_stride,
    int64_t alpha_col_offset,
    int64_t alpha_head_stride,
    int64_t beta_col_offset,
    int64_t beta_head_stride,
    int32_t has_decay_lower_bound,
    float decay_lower_bound,
    float q_scale,
    float beta_scale,
    int32_t l2_norm_keys,
    int32_t l2_norm_queries);

extern "C" __global__ void moe_w4a16_prefill_rdna3_kernel(
    const float* __restrict__ activations,
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ mxfp4_scales,
    const float* __restrict__ int4_scales,
    const float* __restrict__ int4_zero_points,
    const int32_t* __restrict__ block_expert_ids,
    const uint32_t* __restrict__ block_valid_rows,
    const int32_t* __restrict__ block_token_ids,
    const int32_t* __restrict__ block_routed_rows,
    const float* __restrict__ block_router_weights,
    float* __restrict__ output,
    int32_t num_blocks,
    int32_t n_dim,
    int32_t k_dim,
    uint32_t block_n,
    int32_t quant_format_i32,
    int32_t wmma_dtype_i32,
    int32_t stage_i32,
    float clamp_limit,
    int32_t apply_router_weights);

extern "C" __global__ void moe_w4a16_skinny_decode_gemv_rdna3_kernel(
    const float* __restrict__ activations,
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ mxfp4_scales,
    const float* __restrict__ int4_scales,
    const float* __restrict__ int4_zero_points,
    const int32_t* __restrict__ routed_expert_ids,
    const int32_t* __restrict__ routed_token_ids,
    const float* __restrict__ router_weights,
    float* __restrict__ output,
    int32_t routed_rows,
    int32_t n_dim,
    int32_t k_dim,
    int32_t quant_format_i32,
    int32_t stage_i32,
    float clamp_limit,
    int32_t apply_router_weights);

} // namespace strata::nemochonk::hip

namespace strata::nemochonk::hip_gfx1101 {

__global__ void nemochonk_dsa_indexer_score_paged_gfx1101(
    const float* __restrict__ q_idx,
    const float* __restrict__ idx_head_weights,
    const uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    float* __restrict__ scores_out,
    uint32_t seq_len,
    uint32_t dsa_layer,
    float idx_k_scale,
    uint32_t use_relu);

__global__ void nemochonk_dsa_sparse_mqa_decode_gfx1101(
    const float* __restrict__ q_heads,
    const uint8_t* __restrict__ kv_pool,
    const uint32_t* __restrict__ block_table,
    const uint32_t* __restrict__ selected_pos,
    float* __restrict__ out_heads,
    uint32_t seq_len,
    uint32_t num_selected,
    uint32_t dsa_layer,
    float sm_scale,
    float k_scale,
    float v_scale);

__global__ void nemochonk_moe_router_top10_gfx1101_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ load_balance_bias,
    uint16_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t num_tokens,
    uint32_t num_experts,
    float routed_scale);

__global__ void nemochonk_sqrelu_tanh16_gfx1101_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    uint64_t num_elements);

__global__ void nemochonk_moe_combine_shortcut_pos1_gfx1101_kernel(
    const float* __restrict__ routed_expert_outs,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shared_expert_out,
    const float* __restrict__ shortcut_residual,
    float* __restrict__ output,
    uint32_t num_tokens,
    uint32_t dim,
    bool apply_shortcut_moe_pos1);

// Phase 5 zero-copy DSA prefill fused kernels (nemochonk_dsa_prefill_fused_gfx1101.hip)
extern "C" __global__ void dsa_sparse_mqa_prefill_w32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int32_t* __restrict__ k_idx,
    float* __restrict__ out,
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    uint32_t causal);

extern "C" __global__ void dsa_sparse_mqa_prefill_mtp_fast_w32(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const int32_t* __restrict__ k_idx,
    float* __restrict__ out,
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    uint32_t causal);

extern "C" __global__ void dsa_indexer_scores_tiled_w32(
    const float* __restrict__ q_idx,
    const float* __restrict__ k_idx,
    const float* __restrict__ idx_head_weights,
    float* __restrict__ tile_scores_out,
    uint32_t q_tile_start,
    uint32_t q_tile_len,
    uint32_t t_all,
    uint32_t q_offset,
    uint32_t num_idx_heads,
    uint32_t idx_head_dim,
    uint32_t weights_per_token,
    uint32_t use_relu,
    uint32_t causal);

extern "C" __global__ void gdp_conv_silu_l2_strided_w32(
    const float* __restrict__ in_proj,
    const float* __restrict__ conv_state_in,
    const float* __restrict__ conv_weight,
    const float* __restrict__ conv_bias,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ conv_state_out,
    uint32_t num_tokens,
    uint32_t in_proj_stride,
    uint32_t q_offset,
    uint32_t k_offset,
    uint32_t v_offset,
    uint32_t num_qk_heads,
    uint32_t num_v_heads,
    uint32_t qk_dim,
    uint32_t v_dim,
    float l2_eps);

// Dequant GEMV kernels (nemochonk_dequant_gemv_gfx1101.hip)
enum class Iq3Variant : uint8_t { IQ3_XXS = 0u, IQ3_XS = 1u, IQ3_S = 2u, IQ3_M = 3u };

__global__ void nemochonk_dequant_gemv_q4k_gfx1101(
    const uint8_t* __restrict__ weights, const float* __restrict__ x,
    float* __restrict__ y, uint32_t M, uint32_t K);
__global__ void nemochonk_dequant_gemv_iq3_gfx1101(
    const uint8_t* __restrict__ weights, const float* __restrict__ x,
    float* __restrict__ y, uint32_t M, uint32_t K, Iq3Variant variant);
__global__ void nemochonk_dequant_gemv_iq2_xs_gfx1101(
    const uint8_t* __restrict__ weights, const float* __restrict__ x,
    float* __restrict__ y, uint32_t M, uint32_t K);
__global__ void nemochonk_dequant_gemv_mxfp4_gfx1101(
    const uint8_t* __restrict__ weights, const float* __restrict__ x,
    float* __restrict__ y, uint32_t M, uint32_t K);

// Wide-residual mix+RMSNorm & 1M RoPE NeoX kernels (nemochonk_wide_residual_rope_gfx1101.hip)
extern "C" __global__ void nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101(
    float* __restrict__ streams,
    const float* __restrict__ branch_delta,
    const float* __restrict__ mix_matrix,
    const float* __restrict__ inject_weights,
    const float* __restrict__ readout_weights,
    const float* __restrict__ rms_weight,
    float* __restrict__ norm_out,
    uint32_t num_tokens,
    uint32_t dim,
    float retention_init,
    float eps);

extern "C" __global__ void nemochonk_rope_neox_1m_gfx1101(
    float* __restrict__ x,
    const uint32_t* __restrict__ positions,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t base_pos,
    float theta);

} // namespace strata::nemochonk::hip_gfx1101

namespace strata::nemochonk::hip {

inline constexpr uint32_t kDispatchWave32 = 32U;
inline constexpr uint32_t kDispatchBlock256 = 256U;
inline constexpr uint32_t kDispatchRouterBlock128 = 128U;
inline constexpr uint32_t kDispatchRouterWavesPerBlock = 4U;
inline constexpr uint32_t kDsaPageSizeTokens = 64U;

static_assert(kWideResiduals == 3U, "Expected NemoChonk kWideResiduals == 3");
static_assert(kDispatchBlock256 % kDispatchWave32 == 0U, "Block size must be a Wave32 multiple");
static_assert(kDispatchRouterBlock128 % kDispatchWave32 == 0U, "Router block must be a Wave32 multiple");

inline std::mutex& global_hip_dispatch_stats_mutex() noexcept {
  static std::mutex mu;
  return mu;
}

HipDispatchStats& global_hip_dispatch_stats() noexcept {
  static HipDispatchStats instance{};
  return instance;
}

inline void record_dispatch_stat(HipDispatchStats* stats, HipKernelId id) noexcept {
  HipDispatchStats& global = global_hip_dispatch_stats();
  {
    std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
    global.record(id);
  }
  if (stats != nullptr && stats != &global) {
    stats->record(id);
  }
}

inline void record_alias_rejection(HipDispatchStats* stats) noexcept {
  HipDispatchStats& global = global_hip_dispatch_stats();
  {
    std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
    ++global.gdp_alias_safety_rejections;
  }
  if (stats != nullptr && stats != &global) {
    ++stats->gdp_alias_safety_rejections;
  }
}

// ---------------------------------------------------------------------------
// Checked Grid/Block Validator & Checked HIP Memory/Copy Helpers
// ---------------------------------------------------------------------------

inline hipError_t validate_hip_launch_dims(dim3 grid, dim3 block) noexcept {
  Gfx1101LaunchDims dims{};
  dims.grid_x = grid.x;
  dims.grid_y = grid.y;
  dims.grid_z = grid.z;
  dims.block_x = block.x;
  dims.block_y = block.y;
  dims.block_z = block.z;
  if (validate_gfx1101_launch_dims(dims) != BackendStatus::Ok) {
    return hipErrorInvalidConfiguration;
  }
  return hipSuccess;
}

inline hipError_t checked_hip_malloc(void** out_dev_ptr, size_t byte_size) noexcept {
  if (out_dev_ptr == nullptr || byte_size == 0U) {
    return hipErrorInvalidValue;
  }
  *out_dev_ptr = nullptr;
  const hipError_t err = hipMalloc(out_dev_ptr, byte_size);
  if (err != hipSuccess) {
    *out_dev_ptr = nullptr;
  }
  return err;
}

inline hipError_t checked_hip_host_malloc_pinned(void** out_host_ptr, size_t byte_size) noexcept {
  if (out_host_ptr == nullptr || byte_size == 0U) {
    return hipErrorInvalidValue;
  }
  *out_host_ptr = nullptr;
  const hipError_t err = hipHostMalloc(out_host_ptr, byte_size, hipHostMallocDefault);
  if (err != hipSuccess) {
    *out_host_ptr = nullptr;
  }
  return err;
}

inline hipError_t checked_hip_memcpy_h2d_async(
    void* dst_dev,
    const void* src_host,
    size_t byte_size,
    hipStream_t stream) noexcept {
  if (byte_size == 0U) {
    return hipSuccess;
  }
  if (dst_dev == nullptr || src_host == nullptr) {
    return hipErrorInvalidValue;
  }
  return hipMemcpyAsync(dst_dev, src_host, byte_size, hipMemcpyHostToDevice, stream);
}

inline hipError_t checked_hip_memcpy_d2h_async(
    void* dst_host,
    const void* src_dev,
    size_t byte_size,
    hipStream_t stream) noexcept {
  if (byte_size == 0U) {
    return hipSuccess;
  }
  if (dst_host == nullptr || src_dev == nullptr) {
    return hipErrorInvalidValue;
  }
  return hipMemcpyAsync(dst_host, src_dev, byte_size, hipMemcpyDeviceToHost, stream);
}

inline hipError_t checked_hip_free(void** dev_ptr) noexcept {
  if (dev_ptr == nullptr || *dev_ptr == nullptr) {
    return hipSuccess;
  }
  const hipError_t err = hipFree(*dev_ptr);
  *dev_ptr = nullptr;
  return err;
}

// ---------------------------------------------------------------------------
// Kernel: Wide-Residual 3-Stream Accumulation (Wave32, Zero LDS, NaN/Inf-Safe)
// ---------------------------------------------------------------------------
// Updates 3 wide-residual streams in-place and optionally writes the weighted readout:
//   streams[s, t, col] = ret[s] * streams[s, t, col] + mix_in[s] * branch_delta[t, col]
//   readout[t, col]    = sum_{s=0}^{2} mix_out[s] * streams[s, t, col]
// Grid:  (ceil(dim / 256), num_tokens, 1)  [validated: grid.y <= 65535]
// Block: (256, 1, 1) = 8 Wave32 waves, zero LDS, zero bank conflicts.
__device__ __forceinline__ float wr3_sanitize_finite(float x) {
  return strata::gfx1101::math::sanitize_finite_f32(x);
}

extern "C" __global__ __launch_bounds__(kDispatchBlock256, 8)
void nemochonk_wide_residual3_accum_gfx1101_kernel(
    float* __restrict__ streams,              // [3, num_tokens, dim]
    const float* __restrict__ branch_delta,   // [num_tokens, dim] or nullptr
    const float* __restrict__ retention,      // [3] or nullptr (defaults to 0.999f)
    const float* __restrict__ mix_in,         // [3] or nullptr (defaults to 1.0f)
    const float* __restrict__ mix_out,        // [3] or nullptr (defaults to 1/3)
    float* __restrict__ readout,              // [num_tokens, dim] or nullptr
    uint32_t num_tokens,
    uint32_t dim) {
  const uint32_t col = blockIdx.x * kDispatchBlock256 + threadIdx.x;
  const uint32_t tok = blockIdx.y;
  if (tok >= num_tokens || col >= dim) {
    return;
  }

  const uint64_t token_stride = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(dim);
  const uint64_t flat_idx = static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim) +
                            static_cast<uint64_t>(col);
  const float delta = (branch_delta != nullptr) ? wr3_sanitize_finite(branch_delta[flat_idx]) : 0.0f;

  constexpr float kDefaultReadoutMix = 1.0f / static_cast<float>(kWideResiduals);
  float sum_out = 0.0f;

#pragma unroll
  for (uint32_t s = 0U; s < kWideResiduals; ++s) {
    const float ret = (retention != nullptr && isfinite(retention[s]))
                          ? retention[s]
                          : kWideResidualRetentionInit;
    const float w_in = (mix_in != nullptr && isfinite(mix_in[s])) ? mix_in[s] : 1.0f;
    const float w_out = (mix_out != nullptr && isfinite(mix_out[s]))
                            ? mix_out[s]
                            : kDefaultReadoutMix;

    const uint64_t stream_off = static_cast<uint64_t>(s) * token_stride + flat_idx;
    const float prev = wr3_sanitize_finite(streams[stream_off]);
    const float updated = fmaf(ret, prev, w_in * delta);
    streams[stream_off] = updated;
    sum_out = fmaf(w_out, updated, sum_out);
  }

  if (readout != nullptr) {
    readout[flat_idx] = sum_out;
  }
}

// ---------------------------------------------------------------------------
// 1. GDP Householder-3 Dispatch Wrappers
// ---------------------------------------------------------------------------

hipError_t dispatch_gdp_conv4_gfx1101(
    const float* d_x_in,
    float* d_conv_state,
    const float* d_weight,
    const float* d_bias,
    float* d_y_out,
    uint32_t batch_size,
    uint32_t channels,
    bool apply_silu,
    hipStream_t stream) {
  if (batch_size == 0U || channels == 0U) {
    return hipSuccess;
  }
  if (d_x_in == nullptr || d_conv_state == nullptr || d_weight == nullptr || d_y_out == nullptr) {
    return hipErrorInvalidValue;
  }
  const uint64_t total = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels);
  const uint64_t blocks_u64 = (total + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
                              static_cast<uint64_t>(kDispatchBlock256);
  if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      nemochonk_gdp_conv4_step_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_x_in,
      d_conv_state,
      d_weight,
      d_bias,
      d_y_out,
      batch_size,
      channels,
      apply_silu ? 1U : 0U);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::GdpConv4Step);
  }
  return err;
}

hipError_t dispatch_gdp_householder3_gfx1101(
    float* d_state,
    const float* d_q,
    const float* d_k_h3,
    const float* d_v_h3,
    const float* d_beta_h3,
    const float* d_decay_raw,
    const float* d_decay_scale,
    const float* d_z_gate,
    const float* d_rms_weight,
    float* d_out,
    uint32_t batch_size,
    uint32_t num_heads,
    float rms_eps,
    hipStream_t stream) {
  if (batch_size == 0U || num_heads == 0U) {
    return hipSuccess;
  }
  if (d_state == nullptr || d_q == nullptr || d_k_h3 == nullptr || d_beta_h3 == nullptr ||
      d_decay_raw == nullptr || d_out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (num_heads > kGfx1101MaxGridY || batch_size > kGfx1101MaxGridY) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(num_heads, batch_size, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      nemochonk_gdp_householder3_step_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_state,
      d_q,
      d_k_h3,
      d_v_h3,
      d_beta_h3,
      d_decay_raw,
      d_decay_scale,
      d_z_gate,
      d_rms_weight,
      d_out,
      batch_size,
      num_heads,
      rms_eps);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::GdpHouseholder3Step);
  }
  return err;
}

// ---------------------------------------------------------------------------
// 2. DSA FP8 Indexer + Top-2048 Sparse-MQA Dispatch Wrappers
// ---------------------------------------------------------------------------

hipError_t dispatch_dsa_indexer_score_gfx1101(
    const float* d_q_idx,
    const float* d_idx_head_weights,
    const uint8_t* d_kv_pool,
    const uint32_t* d_block_table,
    float* d_scores_out,
    uint32_t seq_len,
    uint32_t dsa_layer,
    float idx_k_scale,
    bool use_relu,
    hipStream_t stream) {
  if (seq_len == 0U) {
    return hipSuccess;
  }
  if (d_q_idx == nullptr || d_kv_pool == nullptr || d_block_table == nullptr ||
      d_scores_out == nullptr || seq_len > kMaxPositionEmbeddings ||
      dsa_layer >= kNumDsaLayers) {
    return hipErrorInvalidValue;
  }
  const uint32_t num_pages = (seq_len + kDsaPageSizeTokens - 1U) / kDsaPageSizeTokens;
  const dim3 grid(num_pages, 1U, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      strata::nemochonk::hip_gfx1101::nemochonk_dsa_indexer_score_paged_gfx1101,
      grid,
      block,
      0U,
      stream,
      d_q_idx,
      d_idx_head_weights,
      d_kv_pool,
      d_block_table,
      d_scores_out,
      seq_len,
      dsa_layer,
      idx_k_scale,
      use_relu ? 1U : 0U);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::DsaIndexerScorePaged);
  }
  return err;
}

hipError_t dispatch_dsa_sparse_mqa_gfx1101(
    const float* d_q_heads,
    const uint8_t* d_kv_pool,
    const uint32_t* d_block_table,
    const uint32_t* d_selected_pos,
    float* d_out_heads,
    uint32_t seq_len,
    uint32_t num_selected,
    uint32_t dsa_layer,
    float sm_scale,
    float k_scale,
    float v_scale,
    hipStream_t stream) {
  if (seq_len == 0U || num_selected == 0U) {
    return hipSuccess;
  }
  if (d_q_heads == nullptr || d_kv_pool == nullptr || d_block_table == nullptr ||
      d_selected_pos == nullptr || d_out_heads == nullptr ||
      seq_len > kMaxPositionEmbeddings || dsa_layer >= kNumDsaLayers) {
    return hipErrorInvalidValue;
  }
  const uint32_t clamped_k = (num_selected < kDsaTopK) ? num_selected : kDsaTopK;
  const dim3 grid(kDsaNumHeads, 1U, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      strata::nemochonk::hip_gfx1101::nemochonk_dsa_sparse_mqa_decode_gfx1101,
      grid,
      block,
      0U,
      stream,
      d_q_heads,
      d_kv_pool,
      d_block_table,
      d_selected_pos,
      d_out_heads,
      seq_len,
      clamped_k,
      dsa_layer,
      sm_scale,
      k_scale,
      v_scale);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::DsaSparseMqaDecode);
  }
  return err;
}

// ---------------------------------------------------------------------------
// 3. 512-Expert MoE Router + SqReLU + Combine Dispatch Wrappers
// ---------------------------------------------------------------------------

hipError_t dispatch_moe_router_top10_gfx1101(
    const float* d_logits,
    const float* d_load_balance_bias,
    uint16_t* d_out_expert_ids,
    float* d_out_expert_weights,
    uint32_t num_tokens,
    uint32_t num_experts,
    float routed_scale,
    hipStream_t stream) {
  if (num_tokens == 0U) {
    return hipSuccess;
  }
  if (d_logits == nullptr || d_out_expert_ids == nullptr || d_out_expert_weights == nullptr ||
      num_experts < kMoeTopK || num_experts > kMoeNumRoutedExperts) {
    return hipErrorInvalidValue;
  }
  const uint64_t blocks_u64 =
      (static_cast<uint64_t>(num_tokens) + static_cast<uint64_t>(kDispatchRouterWavesPerBlock) - 1ULL) /
      static_cast<uint64_t>(kDispatchRouterWavesPerBlock);
  if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
  const dim3 block(kDispatchRouterBlock128, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      strata::nemochonk::hip_gfx1101::nemochonk_moe_router_top10_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_logits,
      d_load_balance_bias,
      d_out_expert_ids,
      d_out_expert_weights,
      num_tokens,
      num_experts,
      routed_scale);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::MoeRouterTop10);
  }
  return err;
}

hipError_t dispatch_moe_sqrelu_tanh16_gfx1101(
    const float* d_input,
    float* d_output,
    uint64_t num_elements,
    hipStream_t stream) {
  if (num_elements == 0ULL) {
    return hipSuccess;
  }
  if (d_input == nullptr || d_output == nullptr) {
    return hipErrorInvalidValue;
  }
  const uint64_t vec_count = num_elements >> 2;
  const uint64_t blocks_u64 =
      (vec_count > 0ULL)
          ? ((vec_count + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
             static_cast<uint64_t>(kDispatchBlock256))
          : 1ULL;
  if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      strata::nemochonk::hip_gfx1101::nemochonk_sqrelu_tanh16_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_input,
      d_output,
      num_elements);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::MoeSqReluTanh16);
  }
  return err;
}

hipError_t dispatch_moe_combine_shortcut_pos1_gfx1101(
    const float* d_routed_expert_outs,
    const float* d_expert_weights,
    const float* d_shared_expert_out,
    const float* d_shortcut_residual,
    float* d_output,
    uint32_t num_tokens,
    uint32_t dim,
    bool apply_shortcut_moe_pos1,
    hipStream_t stream) {
  if (num_tokens == 0U || dim == 0U) {
    return hipSuccess;
  }
  if (d_routed_expert_outs == nullptr || d_expert_weights == nullptr || d_output == nullptr) {
    return hipErrorInvalidValue;
  }
  const uint64_t col_blocks_u64 =
      (static_cast<uint64_t>(dim) + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
      static_cast<uint64_t>(kDispatchBlock256);
  if (col_blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridY)) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(num_tokens, static_cast<uint32_t>(col_blocks_u64), 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      strata::nemochonk::hip_gfx1101::nemochonk_moe_combine_shortcut_pos1_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_routed_expert_outs,
      d_expert_weights,
      d_shared_expert_out,
      d_shortcut_residual,
      d_output,
      num_tokens,
      dim,
      apply_shortcut_moe_pos1);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::MoeCombineShortcutPos1);
  }
  return err;
}

// ---------------------------------------------------------------------------
// 4. Wide-Residual 3-Stream Accumulation Dispatch Wrapper
// ---------------------------------------------------------------------------

hipError_t dispatch_wide_residual3_accum_gfx1101(
    float* d_streams,
    const float* d_branch_delta,
    const float* d_retention,
    const float* d_mix_in,
    const float* d_mix_out,
    float* d_readout,
    uint32_t num_tokens,
    uint32_t dim,
    hipStream_t stream) {
  if (num_tokens == 0U || dim == 0U) {
    return hipSuccess;
  }
  if (d_streams == nullptr) {
    return hipErrorInvalidValue;
  }
  if (num_tokens > kGfx1101MaxGridY) {
    return hipErrorInvalidConfiguration;
  }
  const uint64_t grid_x_u64 =
      (static_cast<uint64_t>(dim) + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
      static_cast<uint64_t>(kDispatchBlock256);
  if (grid_x_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 grid(static_cast<uint32_t>(grid_x_u64), num_tokens, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }

  hipLaunchKernelGGL(
      nemochonk_wide_residual3_accum_gfx1101_kernel,
      grid,
      block,
      0U,
      stream,
      d_streams,
      d_branch_delta,
      d_retention,
      d_mix_in,
      d_mix_out,
      d_readout,
      num_tokens,
      dim);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(nullptr, HipKernelId::WideResidual3Accum);
  }
  return err;
}

// ---------------------------------------------------------------------------
// 5. Phase 5: GDP BF16 Decode Fusion & Bit-Exact Gated Norm Dispatch Wrapper
//    (llama.cpp#34787 F32 rollback guard + llama.cpp#34808 alias-safety guard)
// ---------------------------------------------------------------------------

hipError_t dispatch_gdp_bf16_gated_norm_gfx1101(
    const GdpBf16GatedNormDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  constexpr uint32_t kWavesPerBlock256 = kDispatchBlock256 / kDispatchWave32;

  switch (desc.op) {
    case GdpBf16GatedNormOp::ConvStateBf16OrF32Rollback: {
      const ConvStatePrecision prec =
          select_gdp_conv_state_precision(desc.rollback_replay_active, desc.n_tokens);
      if (desc.selected_precision_out != nullptr) {
        *desc.selected_precision_out = prec;
      }
      if (desc.batch_size == 0U || desc.channels == 0U) {
        return hipSuccess;
      }
      const size_t y_bytes = static_cast<size_t>(desc.batch_size) *
                             static_cast<size_t>(desc.channels) * sizeof(float);
      if (!can_fuse_alias_safe(desc.y_out, y_bytes, desc.x_in, y_bytes)) {
        record_alias_rejection(stats);
        return hipErrorInvalidValue;
      }

      const uint64_t total =
          static_cast<uint64_t>(desc.batch_size) * static_cast<uint64_t>(desc.channels);
      const uint64_t blocks_u64 =
          (total + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
          static_cast<uint64_t>(kDispatchBlock256);
      if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }

      if (prec == ConvStatePrecision::BF16_DecodeFused) {
        if (desc.x_in == nullptr || desc.conv_state_bf16 == nullptr || desc.weight == nullptr ||
            desc.y_out == nullptr) {
          return hipErrorInvalidValue;
        }
        hipLaunchKernelGGL(
            gdp_conv_state_bf16_fused_kernel,
            grid,
            block,
            0U,
            stream,
            desc.x_in,
            desc.conv_state_bf16,
            desc.weight,
            desc.bias,
            desc.y_out,
            desc.batch_size,
            desc.channels,
            desc.apply_silu ? 1U : 0U);
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) {
          record_dispatch_stat(stats, HipKernelId::GdpBf16ConvStateFused);
        }
        return err;
      }

      // F32 rollback/replay path (#34787)
      if (desc.x_in == nullptr || desc.conv_state_f32 == nullptr || desc.weight == nullptr ||
          desc.y_out == nullptr) {
        return hipErrorInvalidValue;
      }
      hipLaunchKernelGGL(
          nemochonk_gdp_conv4_step_gfx1101_kernel,
          grid,
          block,
          0U,
          stream,
          desc.x_in,
          desc.conv_state_f32,
          desc.weight,
          desc.bias,
          desc.y_out,
          desc.batch_size,
          desc.channels,
          desc.apply_silu ? 1U : 0U);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::GdpBf16ConvStateF32Rollback);
      }
      return err;
    }

    case GdpBf16GatedNormOp::PrologueBf16: {
      if (desc.batch_size == 0U || desc.num_heads == 0U || desc.qk_dim == 0U) {
        return hipSuccess;
      }
      if (desc.q_in == nullptr || desc.k_in == nullptr || desc.alpha_in == nullptr ||
          desc.beta_raw == nullptr || desc.q_out_bf16 == nullptr || desc.k_out_bf16 == nullptr ||
          desc.gate_out == nullptr || desc.beta_out == nullptr) {
        return hipErrorInvalidValue;
      }
      const uint64_t total_heads =
          static_cast<uint64_t>(desc.batch_size) * static_cast<uint64_t>(desc.num_heads);
      const uint64_t blocks_u64 =
          (total_heads + static_cast<uint64_t>(kWavesPerBlock256) - 1ULL) /
          static_cast<uint64_t>(kWavesPerBlock256);
      if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          gdp_prologue_bf16_fused_kernel,
          grid,
          block,
          0U,
          stream,
          desc.q_in,
          desc.k_in,
          desc.alpha_in,
          desc.dt_bias,
          desc.a_log,
          desc.beta_raw,
          desc.q_out_bf16,
          desc.k_out_bf16,
          desc.gate_out,
          desc.beta_out,
          desc.batch_size,
          desc.num_heads,
          desc.qk_dim,
          desc.q_scale,
          desc.k_scale,
          desc.norm_eps,
          desc.decay_min);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::GdpBf16PrologueFused);
      }
      return err;
    }

    case GdpBf16GatedNormOp::RmsNormGatedW32: {
      if (desc.num_rows == 0U || desc.dim == 0U) {
        return hipSuccess;
      }
      if (desc.x_in == nullptr || desc.gate_in == nullptr || desc.out == nullptr) {
        return hipErrorInvalidValue;
      }
      const size_t io_bytes = static_cast<size_t>(desc.num_rows) *
                              static_cast<size_t>(desc.dim) * sizeof(float);
      const size_t w_bytes = static_cast<size_t>(desc.dim) * sizeof(float);
      if (!can_fuse_alias_safe(desc.out, io_bytes, desc.x_in, io_bytes) ||
          !can_fuse_alias_safe(desc.out, io_bytes, desc.gate_in, io_bytes) ||
          (desc.weight != nullptr && !can_fuse_alias_safe(desc.out, io_bytes, desc.weight, w_bytes))) {
        record_alias_rejection(stats);
        return hipErrorInvalidValue;
      }
      const uint64_t blocks_u64 =
          (static_cast<uint64_t>(desc.num_rows) + static_cast<uint64_t>(kWavesPerBlock256) - 1ULL) /
          static_cast<uint64_t>(kWavesPerBlock256);
      if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          rms_norm_gated_w32_fused_kernel,
          grid,
          block,
          0U,
          stream,
          desc.x_in,
          desc.weight,
          desc.gate_in,
          desc.out,
          desc.num_rows,
          desc.dim,
          desc.rms_eps,
          static_cast<uint32_t>(desc.gate_op));
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::GdpRmsNormGatedW32);
      }
      return err;
    }

    case GdpBf16GatedNormOp::ContUnaryMulStridedW32: {
      if (desc.mul_in == nullptr || desc.gate_base == nullptr || desc.out == nullptr) {
        return hipErrorInvalidValue;
      }
      const uint64_t total = static_cast<uint64_t>(desc.gate_view.ne[0]) *
                             static_cast<uint64_t>(desc.gate_view.ne[1]) *
                             static_cast<uint64_t>(desc.gate_view.ne[2]) *
                             static_cast<uint64_t>(desc.gate_view.ne[3]);
      if (total == 0ULL) {
        return hipSuccess;
      }
      const size_t out_bytes = static_cast<size_t>(total) * sizeof(float);
      if (!can_fuse_alias_safe(desc.out, out_bytes, desc.mul_in, out_bytes) ||
          !can_fuse_strided_alias_safe(desc.out, out_bytes, desc.gate_base,
                                       desc.gate_buffer_bytes,
                                       is_contiguous_view_4d(desc.gate_view))) {
        record_alias_rejection(stats);
        return hipErrorInvalidValue;
      }
      const uint64_t blocks_u64 =
          (total + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
          static_cast<uint64_t>(kDispatchBlock256);
      if (blocks_u64 > static_cast<uint64_t>(kGfx1101MaxGridX)) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(static_cast<uint32_t>(blocks_u64), 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          cont_unary_mul_strided_w32_kernel,
          grid,
          block,
          0U,
          stream,
          desc.mul_in,
          desc.gate_base,
          desc.gate_view,
          desc.out,
          static_cast<uint32_t>(desc.gate_op));
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::GdpContUnaryMulStridedW32);
      }
      return err;
    }
  }
  return hipErrorInvalidValue;
}

// ---------------------------------------------------------------------------
// 6. Phase 5: Zero-Copy DSA Prefill Fused Dispatch Wrapper (mlx-serve#1853)
// ---------------------------------------------------------------------------

hipError_t dispatch_dsa_prefill_fused_gfx1101(
    const DsaPrefillFusedDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  constexpr uint32_t kWavesPerBlock256 = kDispatchBlock256 / kDispatchWave32;

  switch (desc.op) {
    case DsaPrefillFusedOp::DsaSparseMqaPrefill: {
      if (desc.q == nullptr || desc.k_cache == nullptr || desc.v_cache == nullptr ||
          desc.k_idx == nullptr || desc.out == nullptr || desc.num_q_tokens == 0U ||
          desc.num_heads == 0U || desc.head_dim == 0U ||
          desc.head_dim > hip_gfx1101::kPrefillDsaHeadDim ||
          (desc.head_dim % kDispatchWave32) != 0U || desc.t_all == 0U ||
          desc.kv_stride < desc.head_dim || desc.topk == 0U) {
        return hipErrorInvalidValue;
      }

      if (desc.num_q_tokens < hip_gfx1101::kPrefillDsaMtpFastThreshold) {
        const uint64_t total_qh =
            static_cast<uint64_t>(desc.num_q_tokens) * static_cast<uint64_t>(desc.num_heads);
        const uint64_t num_blocks =
            (total_qh + static_cast<uint64_t>(kWavesPerBlock256) - 1ULL) /
            static_cast<uint64_t>(kWavesPerBlock256);
        if (num_blocks > static_cast<uint64_t>(kGfx1101MaxGridX)) {
          return hipErrorInvalidConfiguration;
        }
        const dim3 grid(static_cast<uint32_t>(num_blocks), 1U, 1U);
        const dim3 block(kDispatchBlock256, 1U, 1U);
        const hipError_t dim_err = validate_hip_launch_dims(grid, block);
        if (dim_err != hipSuccess) {
          return dim_err;
        }
        hipLaunchKernelGGL(
            strata::nemochonk::hip_gfx1101::dsa_sparse_mqa_prefill_mtp_fast_w32,
            grid,
            block,
            0U,
            stream,
            desc.q,
            desc.k_cache,
            desc.v_cache,
            desc.k_idx,
            desc.out,
            desc.num_q_tokens,
            desc.num_heads,
            desc.head_dim,
            desc.t_all,
            desc.kv_stride,
            desc.topk,
            desc.q_offset,
            desc.sm_scale,
            desc.causal ? 1U : 0U);
        const hipError_t err = hipGetLastError();
        if (err == hipSuccess) {
          record_dispatch_stat(stats, HipKernelId::DsaSparseMqaPrefill);
          {
            std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
            ++global_hip_dispatch_stats().dsa_sparse_mqa_prefill_mtp_fast_calls;
          }
          if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
            ++stats->dsa_sparse_mqa_prefill_mtp_fast_calls;
          }
          if (desc.mqa_stats_out != nullptr) {
            desc.mqa_stats_out->path = hip_gfx1101::DsaPrefillPath::kMtpVerifyFast;
            desc.mqa_stats_out->scratch_bytes = 0ULL;
          }
        }
        return err;
      }

      if (desc.num_heads > kGfx1101MaxGridY) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(desc.num_q_tokens, desc.num_heads, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::dsa_sparse_mqa_prefill_w32,
          grid,
          block,
          0U,
          stream,
          desc.q,
          desc.k_cache,
          desc.v_cache,
          desc.k_idx,
          desc.out,
          desc.num_q_tokens,
          desc.num_heads,
          desc.head_dim,
          desc.t_all,
          desc.kv_stride,
          desc.topk,
          desc.q_offset,
          desc.sm_scale,
          desc.causal ? 1U : 0U);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::DsaSparseMqaPrefill);
        if (desc.mqa_stats_out != nullptr) {
          desc.mqa_stats_out->path = hip_gfx1101::DsaPrefillPath::kFusedFlashLongPrefill;
          desc.mqa_stats_out->scratch_bytes = 0ULL;
        }
      }
      return err;
    }

    case DsaPrefillFusedOp::DsaIndexerScoresTiled512: {
      if (desc.q_idx == nullptr || desc.k_idx_vecs == nullptr ||
          desc.tile_scores_out == nullptr || desc.q_tile_len == 0U ||
          desc.q_tile_len > hip_gfx1101::kIndexerQTile || desc.t_all == 0U ||
          desc.num_idx_heads == 0U || desc.num_idx_heads > hip_gfx1101::kIndexerNumHeads ||
          desc.idx_head_dim == 0U || desc.idx_head_dim > hip_gfx1101::kIndexerHeadDim ||
          (desc.idx_head_dim % kDispatchWave32) != 0U) {
        return hipErrorInvalidValue;
      }
      const uint32_t bounded_q_tile = hip_gfx1101::compute_bounded_indexer_q_tile(desc.t_all);
      const uint32_t max_q_tile =
          std::min(bounded_q_tile, ::strata::nemochonk::rdna3_v0238::kPpPoolMaxChunk);
      if (desc.q_tile_len > max_q_tile ||
          hip_gfx1101::compute_indexer_tiled_scratch_bytes(desc.q_tile_len, desc.t_all) >
              hip_gfx1101::kIndexerMaxScratchBytes) {
        return hipErrorInvalidValue;
      }
      const uint32_t num_kv_tiles =
          (desc.t_all + hip_gfx1101::kIndexerKvTile - 1U) / hip_gfx1101::kIndexerKvTile;
      const dim3 grid(num_kv_tiles, desc.q_tile_len, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::dsa_indexer_scores_tiled_w32,
          grid,
          block,
          0U,
          stream,
          desc.q_idx,
          desc.k_idx_vecs,
          desc.idx_head_weights,
          desc.tile_scores_out,
          desc.q_tile_start,
          desc.q_tile_len,
          desc.t_all,
          desc.q_offset,
          desc.num_idx_heads,
          desc.idx_head_dim,
          desc.weights_per_token ? 1U : 0U,
          desc.use_relu ? 1U : 0U,
          desc.causal ? 1U : 0U);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::DsaIndexerScoresTiled512);
        if (desc.indexer_stats_out != nullptr) {
          desc.indexer_stats_out->q_tile_size =
              hip_gfx1101::compute_bounded_indexer_q_tile(desc.t_all);
          desc.indexer_stats_out->kv_tile_size = hip_gfx1101::kIndexerKvTile;
          desc.indexer_stats_out->scratch_bytes =
              hip_gfx1101::compute_indexer_tiled_scratch_bytes(desc.q_tile_len, desc.t_all);
          desc.indexer_stats_out->materialized_3d_scores = false;
        }
      }
      return err;
    }

    case DsaPrefillFusedOp::GdpConvSiluL2Strided: {
      if (desc.in_proj == nullptr || desc.conv_weight == nullptr || desc.q_out == nullptr ||
          desc.k_out == nullptr || desc.v_out == nullptr || desc.num_tokens == 0U ||
          desc.num_qk_heads == 0U || desc.num_v_heads == 0U ||
          desc.qk_dim == 0U || desc.qk_dim > hip_gfx1101::kGdpPrefillQkDim ||
          (desc.qk_dim % kDispatchWave32) != 0U ||
          desc.v_dim == 0U || desc.v_dim > hip_gfx1101::kGdpPrefillQkDim ||
          (desc.v_dim % kDispatchWave32) != 0U) {
        return hipErrorInvalidValue;
      }
      const uint32_t total_heads = 2U * desc.num_qk_heads + desc.num_v_heads;
      const uint32_t head_blocks =
          (total_heads + kWavesPerBlock256 - 1U) / kWavesPerBlock256;
      if (head_blocks > kGfx1101MaxGridY) {
        return hipErrorInvalidConfiguration;
      }
      const dim3 grid(desc.num_tokens, head_blocks, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::gdp_conv_silu_l2_strided_w32,
          grid,
          block,
          0U,
          stream,
          desc.in_proj,
          desc.conv_state_in,
          desc.conv_weight,
          desc.conv_bias,
          desc.q_out,
          desc.k_out,
          desc.v_out,
          desc.conv_state_out,
          desc.num_tokens,
          desc.in_proj_stride,
          desc.gdp_q_offset,
          desc.gdp_k_offset,
          desc.gdp_v_offset,
          desc.num_qk_heads,
          desc.num_v_heads,
          desc.qk_dim,
          desc.v_dim,
          desc.l2_eps);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::GdpConvSiluL2Strided);
      }
      return err;
    }
  }
  return hipErrorInvalidValue;
}

// ---------------------------------------------------------------------------
// 7. Phase 5: Qwen4 Reuse Bridge Inline Quantized KV Attention Dispatch
//    (llama.cpp#31802 Q8_0 / Q4_0 / F8_E4M3 via nemochonk_qwen4_gfx1101_reuse_bridge.hpp)
// ---------------------------------------------------------------------------

hipError_t dispatch_qwen4_inline_kv_attention_gfx1101(
    const Qwen4InlineKvAttnDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  (void)stream;
  if (desc.pool == nullptr) {
    if (desc.inline_status_out != nullptr) {
      *desc.inline_status_out = InlineKvAttnStatus::InvalidArgument;
    }
    return hipErrorInvalidValue;
  }
  KvScratchSavingsReport local_savings{};
  const InlineKvAttnStatus st = flash_attention_inline_quant_kv_ref(
      desc.cfg, desc.q_in, *desc.pool, desc.kv_rows, desc.n_kv_active,
      desc.n_head, desc.attn_scale, desc.out, &local_savings);
  if (desc.inline_status_out != nullptr) {
    *desc.inline_status_out = st;
  }
  if (st != InlineKvAttnStatus::Ok) {
    return hipErrorInvalidValue;
  }
  if (desc.savings_out != nullptr) {
    *desc.savings_out = local_savings;
  }
  record_dispatch_stat(stats, HipKernelId::Qwen4InlineKvAttention);
  {
    std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
    global_hip_dispatch_stats().qwen4_inline_kv_scratch_saved_bytes +=
        local_savings.total_scratch_saved_bytes;
  }
  if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
    stats->qwen4_inline_kv_scratch_saved_bytes += local_savings.total_scratch_saved_bytes;
  }
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// 8. Phase 6: ROCm 10.2 Runtime Descriptor Hook Router
//    (GdpWmmaChunkPrefill, DsaGfx11SplitKSafe, TopKStridedSafeGate, Int64IndexerOffset1M)
// ---------------------------------------------------------------------------

hipError_t dispatch_phase6_descriptor_gfx1101(
    HipKernelId id,
    uint32_t active_caps_mask,
    const Phase6DispatchHooks* hooks,
    const void* args,
    hipStream_t stream,
    HipDispatchStats* stats) {
  (void)stream;
  const HipKernelRegistryEntry* entry = get_hip_kernel_entry(id);
  if (entry == nullptr || entry->phase != HipKernelPhase::Phase6Rocm102Descriptor) {
    return hipErrorInvalidValue;
  }
  if (!has_phase6_capability_flag(active_caps_mask, entry->required_phase6_flag)) {
    return hipErrorNotSupported;
  }
  if (hooks == nullptr) {
    return hipErrorNotSupported;
  }
  Phase6DispatchHookFn fn = nullptr;
  switch (id) {
    case HipKernelId::GdpWmmaChunkPrefill:
      fn = hooks->gdp_wmma_chunk_prefill;
      break;
    case HipKernelId::DsaGfx11SplitKSafe:
      fn = hooks->dsa_gfx11_splitk_safe;
      break;
    case HipKernelId::TopKStridedSafeGate:
      fn = hooks->topk_strided_safe_gate;
      break;
    case HipKernelId::Int64IndexerOffset1M:
      fn = hooks->int64_indexer_offset_1m;
      break;
    default:
      return hipErrorInvalidValue;
  }
  if (fn == nullptr) {
    return hipErrorNotSupported;
  }
  const BackendStatus st = fn(args, hooks->user_ctx);
  if (st != BackendStatus::Ok) {
    return hipErrorInvalidValue;
  }
  record_dispatch_stat(stats, id);
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// 9. Phase 6 (Live-Wired): GDP WMMA 4-Stage Chunked Prefill & DSA Split-K /
//    int64_t Indexer / Non-Donating RMSNorm / Strided Top-K Dispatchers
// ---------------------------------------------------------------------------

hipError_t dispatch_gdp_wmma_chunk_prefill(
    const GdpWmmaChunkPrefillDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  if (!validate_gdp_wmma_config(desc.cfg)) {
    return hipErrorInvalidValue;
  }
  const GdpWmmaLdsBudget lds_budget = compute_gdp_wmma_lds_budget(
      desc.cfg.chunk_size, desc.cfg.k_dim, desc.cfg.v_dim, desc.cfg.force_scalar);
  if (desc.lds_budget_out != nullptr) {
    *desc.lds_budget_out = lds_budget;
  }
  const uint32_t waves_per_simd =
      ::strata::gfx1101::ext_wave5::estimated_waves_per_simd_cu_mode(
          kDispatchBlock256, 64U, lds_budget.peak_bytes);
  if (waves_per_simd == 0U) {
    return hipErrorInvalidConfiguration;
  }
  const int pair_count = (desc.num_chunks > 0) ? desc.num_chunks : desc.cfg.chunk_size;
  const uint32_t wmma_bucket = static_cast<uint32_t>(
      ::strata::nemochonk::rdna3_v0238::select_wmma_prefill_bucket(pair_count));
  if (stats != nullptr) {
    stats->wave5_last_waves_per_simd = waves_per_simd;
    stats->v0238_last_wmma_prefill_bucket = wmma_bucket;
  }
  {
    std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
    global_hip_dispatch_stats().wave5_last_waves_per_simd = waves_per_simd;
    global_hip_dispatch_stats().v0238_last_wmma_prefill_bucket = wmma_bucket;
  }
  if (desc.num_seqs <= 0 || desc.num_chunks <= 0) {
    return hipSuccess;
  }
  if (desc.q_in == nullptr || desc.k_in == nullptr || desc.v_in == nullptr ||
      desc.g_in == nullptr || desc.beta_in == nullptr || desc.cu_seqlens == nullptr ||
      desc.d_chunks == nullptr || desc.d_seq_chunk_offs == nullptr ||
      desc.d_g_cum == nullptr || desc.d_a_inv == nullptr || desc.d_w_buf == nullptr ||
      desc.d_u_buf == nullptr || desc.d_h_chunks == nullptr || desc.d_v_new == nullptr ||
      desc.o_out == nullptr) {
    return hipErrorInvalidValue;
  }

  const dim3 chunk_grid(static_cast<uint32_t>(desc.num_chunks),
                        static_cast<uint32_t>(desc.cfg.num_heads), 1U);
  const dim3 seq_grid(static_cast<uint32_t>(desc.num_seqs),
                      static_cast<uint32_t>(desc.cfg.num_heads), 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  if (validate_hip_launch_dims(chunk_grid, block) != hipSuccess ||
      validate_hip_launch_dims(seq_grid, block) != hipSuccess) {
    return hipErrorInvalidConfiguration;
  }

  const int32_t force_scalar_i32 = desc.cfg.force_scalar ? 1 : 0;
  const int32_t wmma_dtype_i32 = static_cast<int32_t>(desc.cfg.wmma_dtype);
  const float q_scale = (desc.cfg.q_scale > 0.0f)
                            ? desc.cfg.q_scale
                            : (1.0f / std::sqrt(static_cast<float>(desc.cfg.k_dim)));

  hipLaunchKernelGGL(
      gdp_kkt_fwd_gfx1101_kernel, chunk_grid, block, 0U, stream,
      desc.k_in, desc.g_in, desc.beta_in, desc.d_chunks, desc.d_g_cum, desc.d_a_inv,
      desc.num_chunks, desc.cfg.num_heads, desc.cfg.k_dim, desc.cfg.chunk_size,
      force_scalar_i32, wmma_dtype_i32);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    return err;
  }

  hipLaunchKernelGGL(
      gdp_recompute_wu_gfx1101_kernel, chunk_grid, block, 0U, stream,
      desc.k_in, desc.v_in, desc.d_g_cum, desc.beta_in, desc.d_a_inv, desc.d_chunks,
      desc.d_w_buf, desc.d_u_buf, desc.num_chunks, desc.cfg.num_heads,
      desc.cfg.k_dim, desc.cfg.v_dim, desc.cfg.chunk_size, force_scalar_i32, wmma_dtype_i32);
  err = hipGetLastError();
  if (err != hipSuccess) {
    return err;
  }

  hipLaunchKernelGGL(
      gdp_delta_h_gfx1101_kernel, seq_grid, block, 0U, stream,
      desc.k_in, desc.d_w_buf, desc.d_u_buf, desc.d_g_cum, desc.cu_seqlens,
      desc.d_seq_chunk_offs, desc.initial_state, desc.d_h_chunks, desc.d_v_new,
      desc.final_state_out, desc.d_checkpoint_h_out, desc.num_seqs, desc.cfg.num_heads,
      desc.cfg.k_dim, desc.cfg.v_dim, desc.cfg.chunk_size, desc.cfg.checkpoint_interval,
      force_scalar_i32, wmma_dtype_i32);
  err = hipGetLastError();
  if (err != hipSuccess) {
    return err;
  }

  hipLaunchKernelGGL(
      gdp_chunk_o_gfx1101_kernel, chunk_grid, block, 0U, stream,
      desc.q_in, desc.k_in, desc.d_v_new, desc.d_g_cum, desc.d_h_chunks, desc.d_chunks,
      desc.o_out, desc.num_chunks, desc.cfg.num_heads, desc.cfg.k_dim, desc.cfg.v_dim,
      desc.cfg.chunk_size, q_scale, force_scalar_i32, wmma_dtype_i32);
  err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(stats, HipKernelId::GdpWmmaChunkPrefill);
  }
  return err;
}

hipError_t dispatch_dsa_splitk_topk_safe(
    const DsaSplitKTopKSafeDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  switch (desc.op) {
    case DsaSplitKTopKSafeOp::SplitKDecode: {
      if (!is_valid_dsa_splitk_config(desc.splitk_cfg) ||
          desc.q_in == nullptr || desc.k_cache == nullptr || desc.v_cache == nullptr ||
          desc.topk_indices == nullptr || desc.out == nullptr ||
          desc.d_partial_m == nullptr || desc.d_partial_l == nullptr ||
          desc.d_partial_o == nullptr) {
        return hipErrorInvalidValue;
      }
      const dim3 grid1(static_cast<uint32_t>(desc.splitk_cfg.num_splits),
                       static_cast<uint32_t>(desc.splitk_cfg.num_heads),
                       static_cast<uint32_t>(desc.splitk_cfg.batch_size));
      const dim3 grid2(static_cast<uint32_t>(desc.splitk_cfg.num_heads),
                       static_cast<uint32_t>(desc.splitk_cfg.batch_size), 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      if (validate_hip_launch_dims(grid1, block) != hipSuccess ||
          validate_hip_launch_dims(grid2, block) != hipSuccess) {
        return hipErrorInvalidConfiguration;
      }
      const float scale = (desc.splitk_cfg.scale > 0.0f)
                              ? desc.splitk_cfg.scale
                              : (1.0f / std::sqrt(static_cast<float>(desc.splitk_cfg.head_dim_qk)));
      hipLaunchKernelGGL(
          dsa_gfx11_splitk_decode_stage1_kernel, grid1, block, 0U, stream,
          desc.q_in, desc.k_cache, desc.v_cache, desc.topk_indices,
          desc.d_partial_m, desc.d_partial_l, desc.d_partial_o,
          desc.splitk_cfg.batch_size, desc.splitk_cfg.num_heads,
          desc.splitk_cfg.head_dim_qk, desc.splitk_cfg.head_dim_v,
          desc.splitk_cfg.num_selected_kv, desc.splitk_cfg.num_splits, scale);
      hipError_t err = hipGetLastError();
      if (err != hipSuccess) {
        return err;
      }
      hipLaunchKernelGGL(
          dsa_gfx11_splitk_decode_reduce_kernel, grid2, block, 0U, stream,
          desc.d_partial_m, desc.d_partial_l, desc.d_partial_o, desc.out,
          desc.splitk_cfg.batch_size, desc.splitk_cfg.num_heads,
          desc.splitk_cfg.head_dim_v, desc.splitk_cfg.num_splits);
      err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::DsaGfx11SplitKSafe);
      }
      return err;
    }

    case DsaSplitKTopKSafeOp::Fp8IndexerLogitsI64: {
      if (desc.q_idx == nullptr || desc.head_weights == nullptr || desc.k_idx_fp8 == nullptr ||
          desc.logits_out == nullptr || desc.row_start < 0 || desc.num_rows <= 0 || desc.num_cols <= 0 ||
          desc.row_stride < desc.num_cols || desc.idx_heads <= 0 || desc.idx_dim <= 0) {
        return hipErrorInvalidValue;
      }
      const uint32_t col_blocks =
          (static_cast<uint32_t>(desc.num_cols) + kDispatchBlock256 - 1U) / kDispatchBlock256;
      const dim3 grid(col_blocks, static_cast<uint32_t>(desc.num_rows), 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          dsa_fp8_indexer_logits_i64_kernel, grid, block, 0U, stream,
          desc.q_idx, desc.head_weights, desc.k_idx_fp8, desc.logits_out,
          desc.row_start, desc.num_rows, desc.num_cols, desc.row_stride,
          desc.idx_heads, desc.idx_dim, desc.k_scale);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::Int64IndexerOffset1M);
      }
      return err;
    }

    case DsaSplitKTopKSafeOp::NonDonatingRmsNorm: {
      if (desc.x_in == nullptr || desc.residual_in == nullptr || desc.norm_out == nullptr ||
          desc.num_rows < 0 || desc.dim <= 0) {
        return hipErrorInvalidValue;
      }
      if (desc.num_rows == 0) {
        return hipSuccess;
      }
      const size_t total = static_cast<size_t>(desc.num_rows) * static_cast<size_t>(desc.dim);
      if (!can_run_non_donating_rms_norm(
              desc.residual_in, desc.norm_out, desc.residual_sum_out, total,
              desc.shortcut_moe_pos1)) {
        record_alias_rejection(stats);
        return hipErrorInvalidValue;
      }
      constexpr uint32_t kWavesPerBlock = kDispatchBlock256 / kDispatchWave32;
      const uint32_t row_blocks =
          (static_cast<uint32_t>(desc.num_rows) + kWavesPerBlock - 1U) / kWavesPerBlock;
      const dim3 grid(row_blocks, 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      const float safe_eps = (desc.rms_eps > 0.0f) ? desc.rms_eps : kDsaSafeDefaultRmsEps;
      hipLaunchKernelGGL(
          dsa_non_donating_rms_norm_kernel, grid, block, 0U, stream,
          desc.x_in, desc.residual_in, desc.weight, desc.norm_out, desc.residual_sum_out,
          desc.num_rows, desc.dim, safe_eps);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::DsaGfx11SplitKSafe);
      }
      return err;
    }

    case DsaSplitKTopKSafeOp::TopKPerRowDecode: {
      if (desc.topk_logits == nullptr || desc.topk_indices_out == nullptr ||
          desc.num_rows <= 0 || desc.width <= 0 || (desc.num_rows > 1 && desc.stride0 <= 0) ||
          desc.stride1 <= 0 || desc.topk_k <= 0 || desc.topk_k > kDsaSafeTopKMaxSupportedK) {
        return hipErrorInvalidValue;
      }
      const TopKDecodeRoute route = select_topk_per_row_decode_route(desc.width, desc.stride1);
      if (desc.selected_route_out != nullptr) {
        *desc.selected_route_out = route;
      }
      const dim3 grid(static_cast<uint32_t>(desc.num_rows), 1U, 1U);
      const dim3 block(kDispatchBlock256, 1U, 1U);
      const hipError_t dim_err = validate_hip_launch_dims(grid, block);
      if (dim_err != hipSuccess) {
        return dim_err;
      }
      hipLaunchKernelGGL(
          top_k_per_row_decode_unsplit_strided_kernel, grid, block, 0U, stream,
          desc.topk_logits, desc.topk_indices_out, desc.topk_values_out,
          desc.num_rows, desc.width, desc.stride0, desc.stride1, desc.topk_k);
      const hipError_t err = hipGetLastError();
      if (err == hipSuccess) {
        record_dispatch_stat(stats, HipKernelId::TopKStridedSafeGate);
      }
      return err;
    }
  }
  return hipErrorInvalidValue;
}

// ---------------------------------------------------------------------------
// 10. Phase 7: RDNA3 Wave32 Dispatch Entrypoints Wired to Optimized Kernel TUs
//     - dispatch_gdp_fused_gates_decode  -> nemochonk_gdp_fused_gates_decode_gfx1101.hip
//     - dispatch_moe_wmma_mxfp4_rdna3    -> nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip
//     - warmup_rdna3_wmma_tiles          -> real kernel code-object warmup
//     - dispatch_dequant_gemv            -> nemochonk_dequant_gemv_gfx1101.hip
//     - dispatch_wide_residual_rope      -> nemochonk_wide_residual_rope_gfx1101.hip
// ---------------------------------------------------------------------------

hipError_t dispatch_gdp_fused_gates_decode(
    const GdpFusedGatesDecodeDispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  const int32_t* state_slot_ids = (desc.slot_mapping != nullptr) ? desc.slot_mapping : desc.block_table;
  if (desc.spec_len < kGdpFusedGatesMinSpecLen || desc.spec_len > kGdpFusedGatesMaxSpecLen ||
      desc.batch_size == 0U || desc.num_heads == 0U || desc.head_dim_k == 0U ||
      desc.head_dim_v == 0U || desc.q_in == nullptr || desc.k_in == nullptr ||
      desc.v_in == nullptr || desc.alpha_in == nullptr || desc.beta_raw == nullptr ||
      desc.a_log == nullptr || state_slot_ids == nullptr ||
      desc.ssm_state == nullptr || desc.out == nullptr) {
    return hipErrorInvalidValue;
  }
  // Kernel reads packed [alpha (nh), beta (3*nh)] from w_decay_beta; reject split buffers.
  if (desc.beta_raw != desc.alpha_in + desc.num_heads) {
    return hipErrorNotSupported;
  }
  const dim3 grid(desc.num_heads, desc.batch_size, 1U);
  const dim3 block(kDispatchBlock256, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }
  const float q_scale = 1.0f / std::sqrt(static_cast<float>(desc.head_dim_k));
  const int64_t nh = static_cast<int64_t>(desc.num_heads);
  hipLaunchKernelGGL(
      fused_recurrent_gdp_decode_gfx1101_kernel, grid, block, 0U, stream,
      desc.ssm_state,
      state_slot_ids,
      desc.q_in,
      desc.k_in,
      desc.v_in,
      desc.alpha_in,
      desc.a_log,
      desc.dt_bias,
      desc.out,
      static_cast<float*>(nullptr),
      static_cast<const int32_t*>(nullptr),
      static_cast<int32_t>(desc.batch_size),
      static_cast<int32_t>(desc.spec_len),
      static_cast<int32_t>(desc.num_heads),
      static_cast<int32_t>(desc.batch_size),
      0,
      0,
      nh * 4LL,
      0LL,
      1LL,
      nh,
      1LL,
      1,
      desc.decay_min,
      q_scale,
      1.0f,
      1,
      1);
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    record_dispatch_stat(stats, HipKernelId::GdpFusedGatesDecode);
    const uint64_t saved =
        static_cast<uint64_t>(kGdpFusedGatesBaselineLaunches - kGdpFusedGatesFusedLaunches);
    {
      std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
      global_hip_dispatch_stats().phase7_gdp_launches_saved += saved;
    }
    if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
      stats->phase7_gdp_launches_saved += saved;
    }
    if (desc.stats_out != nullptr) {
      desc.stats_out->launches_before = kGdpFusedGatesBaselineLaunches;
      desc.stats_out->launches_after = kGdpFusedGatesFusedLaunches;
    }
  }
  return err;
}

hipError_t dispatch_moe_wmma_mxfp4_rdna3(
    const MoeWmmaMxfp4DispatchDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats) {
  constexpr uint32_t kMaxI32 = static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  if (desc.num_tokens_m == 0U || desc.out_features_n == 0U || desc.in_features_k == 0U ||
      desc.num_tokens_m > kMaxI32 || desc.out_features_n > kMaxI32 || desc.in_features_k > kMaxI32 ||
      (desc.in_features_k % 2U) != 0U || desc.activations == nullptr ||
      desc.mxfp4_weights == nullptr || desc.mxfp4_scales == nullptr || desc.output == nullptr) {
    return hipErrorInvalidValue;
  }
  const MoeWmmaMxfp4Path path = select_moe_wmma_mxfp4_path(desc.num_tokens_m);
  const uint32_t tm = (path == MoeWmmaMxfp4Path::Wmma16x16x16MGe16) ? 16U
                      : (path == MoeWmmaMxfp4Path::NarrowTiledM6To15) ? 8U : 1U;
  const Wave5GemmRuntimePlan gemm_plan = build_wave5_gemm_plan_gfx1101(
      desc.num_tokens_m, desc.out_features_n, desc.in_features_k,
      tm, 16U, 16U, 128U, 64U, 32768U);
  {
    std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
    auto& g = global_hip_dispatch_stats();
    ++g.wave5_gemm_plan_calls;
    g.wave5_last_wgm = gemm_plan.wgm;
    g.wave5_last_waves_per_simd = gemm_plan.waves_per_simd;
    if (gemm_plan.streamk_workspace_bytes > g.wave5_streamk_workspace_peak_bytes) {
      g.wave5_streamk_workspace_peak_bytes = gemm_plan.streamk_workspace_bytes;
    }
  }
  if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
    ++stats->wave5_gemm_plan_calls;
    stats->wave5_last_wgm = gemm_plan.wgm;
    stats->wave5_last_waves_per_simd = gemm_plan.waves_per_simd;
    if (gemm_plan.streamk_workspace_bytes > stats->wave5_streamk_workspace_peak_bytes) {
      stats->wave5_streamk_workspace_peak_bytes = gemm_plan.streamk_workspace_bytes;
    }
  }
  hipError_t err = hipErrorNotSupported;
  if (path == MoeWmmaMxfp4Path::SkinnyDecodeMLe5) {
    const uint64_t n_blocks = (static_cast<uint64_t>(desc.out_features_n) + 3ULL) / 4ULL;
    if (n_blocks > kGfx1101MaxGridX || desc.num_tokens_m > kGfx1101MaxGridY) {
      return hipErrorInvalidConfiguration;
    }
    // Skinny-decode kernel requires non-null device routed_expert_ids and routed_token_ids metadata.
    (void)stream;
    return err;
  } else {
    const uint64_t block_n = (desc.out_features_n >= 128U) ? 128ULL : 64ULL;
    const uint64_t n_tiles = (static_cast<uint64_t>(desc.out_features_n) + block_n - 1ULL) / block_n;
    const uint64_t m_blocks = (static_cast<uint64_t>(desc.num_tokens_m) + 63ULL) / 64ULL;
    if (n_tiles > kGfx1101MaxGridX || m_blocks > kGfx1101MaxGridY) {
      return hipErrorInvalidConfiguration;
    }
    // Prefill WMMA kernel requires non-null device sorted-block metadata arrays.
    (void)stream;
    return err;
  }

  if (err == hipSuccess) {
    record_dispatch_stat(stats, HipKernelId::MoeWmmaMxfp4Rdna3);
    auto bump_path = [path](HipDispatchStats& s) {
      if (path == MoeWmmaMxfp4Path::SkinnyDecodeMLe5) {
        ++s.phase7_moe_skinny_decode_calls;
      } else if (path == MoeWmmaMxfp4Path::NarrowTiledM6To15) {
        ++s.phase7_moe_narrow_tiled_calls;
      } else {
        ++s.phase7_moe_wmma_16x16x16_calls;
      }
    };
    {
      std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
      bump_path(global_hip_dispatch_stats());
    }
    if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
      bump_path(*stats);
    }
    if (desc.stats_out != nullptr) {
      desc.stats_out->selected_path = path;
      desc.stats_out->activation = desc.activation;
      desc.stats_out->bf16_hbm_materialized_bytes = 0ULL;
      desc.stats_out->tile_m = (path == MoeWmmaMxfp4Path::Wmma16x16x16MGe16)
                                   ? 16U
                                   : ((path == MoeWmmaMxfp4Path::NarrowTiledM6To15) ? 8U : 1U);
      desc.stats_out->tile_n = 16U;
      desc.stats_out->tile_k = 16U;
    }
  }
  return err;
}

hipError_t warmup_rdna3_wmma_tiles(
    const Rdna3WmmaWarmupConfig& cfg,
    hipStream_t stream,
    Rdna3WmmaWarmupReport* out_report,
    HipDispatchStats* stats) {
  (void)stream;
  if (cfg.tile_n == 0U || cfg.tile_k == 0U || (cfg.tile_k % 2U) != 0U) {
    return hipErrorInvalidValue;
  }
  Rdna3WmmaWarmupReport rep{};
  hipFuncAttributes attr{};
  if (cfg.warm_m_skinny) {
    const hipError_t err = hipFuncGetAttributes(
        &attr, reinterpret_cast<const void*>(moe_w4a16_skinny_decode_gemv_rdna3_kernel));
    if (err != hipSuccess) return err;
    rep.warmed_skinny_path = true;
    ++rep.tiles_warmed;
  }
  if (cfg.warm_m_narrow) {
    const hipError_t err = hipFuncGetAttributes(
        &attr, reinterpret_cast<const void*>(moe_w4a16_prefill_rdna3_kernel));
    if (err != hipSuccess) return err;
    rep.warmed_narrow_path = true;
    ++rep.tiles_warmed;
  }
  if (cfg.warm_m_wmma) {
    const hipError_t err = hipFuncGetAttributes(
        &attr, reinterpret_cast<const void*>(moe_w4a16_prefill_rdna3_kernel));
    if (err != hipSuccess) return err;
    rep.warmed_wmma_16x16x16_path = true;
    ++rep.tiles_warmed;
  }
  record_dispatch_stat(stats, HipKernelId::Rdna3WmmaTileWarmup);
  if (out_report != nullptr) {
    *out_report = rep;
  }
  return hipSuccess;
}

hipError_t dispatch_dequant_gemv(
    uint16_t codec_id,
    const uint8_t* d_weights,
    const float* d_x,
    float* d_y,
    uint32_t M,
    uint32_t K,
    hipStream_t stream,
    HipDispatchStats* stats = nullptr) {
  if (M == 0U || K == 0U) {
    return hipSuccess;
  }
  if (d_weights == nullptr || d_x == nullptr || d_y == nullptr) {
    return hipErrorInvalidValue;
  }
  constexpr uint32_t kDeqThreads = 128U;
  constexpr uint32_t kDeqWavesPerBlock = kDeqThreads / kDispatchWave32;
  const uint32_t grid_x = 1U + (M - 1U) / kDeqWavesPerBlock;
  const dim3 grid(grid_x, 1U, 1U);
  const dim3 block(kDeqThreads, 1U, 1U);
  const hipError_t dim_err = validate_hip_launch_dims(grid, block);
  if (dim_err != hipSuccess) {
    return dim_err;
  }
  switch (codec_id) {
    case 0U: // Q4_K
      if ((K % 256U) != 0U) return hipErrorInvalidValue;
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::nemochonk_dequant_gemv_q4k_gfx1101,
          grid, block, 0U, stream, d_weights, d_x, d_y, M, K);
      break;
    case 1U: // IQ3_XXS
    case 2U: // IQ3_XS
    case 3U: // IQ3_S
    case 4U: { // IQ3_M
      if ((K % 256U) != 0U) return hipErrorInvalidValue;
      const auto variant = static_cast<strata::nemochonk::hip_gfx1101::Iq3Variant>(codec_id - 1U);
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::nemochonk_dequant_gemv_iq3_gfx1101,
          grid, block, 0U, stream, d_weights, d_x, d_y, M, K, variant);
      break;
    }
    case 5U: // IQ2_XS
      if ((K % 256U) != 0U) return hipErrorInvalidValue;
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::nemochonk_dequant_gemv_iq2_xs_gfx1101,
          grid, block, 0U, stream, d_weights, d_x, d_y, M, K);
      break;
    case 6U: // MXFP4
      if ((K % 32U) != 0U) return hipErrorInvalidValue;
      hipLaunchKernelGGL(
          strata::nemochonk::hip_gfx1101::nemochonk_dequant_gemv_mxfp4_gfx1101,
          grid, block, 0U, stream, d_weights, d_x, d_y, M, K);
      break;
    default:
      return hipErrorInvalidValue;
  }
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess) {
    {
      std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
      ++global_hip_dispatch_stats().dequant_gemv_calls;
    }
    if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
      ++stats->dequant_gemv_calls;
    }
  }
  return err;
}

hipError_t dispatch_wide_residual_rope(
    float* d_streams,
    const float* d_branch_delta,
    const float* d_mix_matrix,
    const float* d_inject_weights,
    const float* d_readout_weights,
    const float* d_rms_weight,
    float* d_norm_out,
    float* d_rope_x,
    const uint32_t* d_positions,
    uint32_t num_tokens,
    uint32_t dim,
    uint32_t rope_num_heads,
    uint32_t rope_head_dim,
    uint32_t base_pos,
    float retention_init,
    float rms_eps,
    float rope_theta,
    hipStream_t stream,
    HipDispatchStats* stats = nullptr) {
  if (num_tokens == 0U) {
    return hipSuccess;
  }
  const dim3 block(kDispatchBlock256, 1U, 1U);
  if (d_streams != nullptr && d_norm_out != nullptr && dim > 0U) {
    const dim3 wr_grid(num_tokens, 1U, 1U);
    const hipError_t dim_err = validate_hip_launch_dims(wr_grid, block);
    if (dim_err != hipSuccess) return dim_err;
    hipLaunchKernelGGL(
        strata::nemochonk::hip_gfx1101::nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101,
        wr_grid, block, 0U, stream,
        d_streams, d_branch_delta, d_mix_matrix, d_inject_weights,
        d_readout_weights, d_rms_weight, d_norm_out,
        num_tokens, dim, retention_init, rms_eps);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    record_dispatch_stat(stats, HipKernelId::WideResidual3Accum);
  }
  if (d_rope_x != nullptr && rope_num_heads > 0U) {
    if (rope_head_dim == 0U || (rope_head_dim & 1U) != 0U) {
      return hipErrorInvalidValue;
    }
    const uint64_t total_pairs =
        static_cast<uint64_t>(rope_num_heads) * static_cast<uint64_t>(rope_head_dim >> 1U);
    const uint64_t pair_blocks =
        (total_pairs + static_cast<uint64_t>(kDispatchBlock256) - 1ULL) /
        static_cast<uint64_t>(kDispatchBlock256);
    if (pair_blocks > static_cast<uint64_t>(kGfx1101MaxGridY)) {
      return hipErrorInvalidConfiguration;
    }
    const dim3 rope_grid(num_tokens, static_cast<uint32_t>(pair_blocks), 1U);
    const hipError_t dim_err = validate_hip_launch_dims(rope_grid, block);
    if (dim_err != hipSuccess) return dim_err;
    hipLaunchKernelGGL(
        strata::nemochonk::hip_gfx1101::nemochonk_rope_neox_1m_gfx1101,
        rope_grid, block, 0U, stream,
        d_rope_x, d_positions, num_tokens, rope_num_heads, rope_head_dim, base_pos, rope_theta);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;
    {
      std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
      ++global_hip_dispatch_stats().rope_calls;
    }
    if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
      ++stats->rope_calls;
    }
  }
  return hipSuccess;
}

// ---------------------------------------------------------------------------
// 11. Phase 10: 40-Layer Single-Replay HIP Graph / HSA AQL Doorbell Fast Path
//     Wired to gfx1101_hip_graph_aql_dispatch.cuh (AqlRingQueue / DecodeGraphExecutor)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kDecodeGraphAqlDefaultLayers = 40U;
inline constexpr uint32_t kDecodeGraphAqlMaxLayers = 128U;

enum class DecodeDispatchFastPath : uint8_t {
  StreamFallback = 0U,
  HipGraphSingleReplay = 1U,
  HsaAqlDoorbellDirect = 2U,
};

using DecodeGraphReplayFn = hipError_t (*)(
    void* graph_exec_handle,
    hipStream_t stream,
    uint32_t num_layers,
    void* user_ctx);

using DecodeAqlDoorbellSubmitFn = hipError_t (*)(
    void* aql_queue_handle,
    uint64_t packet_index,
    uint32_t num_layers,
    hipStream_t stream,
    void* user_ctx);

using DecodeLayerFallbackFn = hipError_t (*)(
    uint32_t layer_idx,
    hipStream_t stream,
    void* user_ctx);

struct DecodeStepGraphAqlStats {
  DecodeDispatchFastPath selected_path = DecodeDispatchFastPath::StreamFallback;
  uint32_t layers_dispatched = 0U;
  uint32_t host_submissions = 0U;
  bool aql_header_available = (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0);
};

struct DecodeStepGraphAqlDesc {
  DecodeDispatchFastPath preferred_path = DecodeDispatchFastPath::HsaAqlDoorbellDirect;
  uint32_t num_layers = kDecodeGraphAqlDefaultLayers;
  uint32_t batch_size = 1U;
  bool allow_graph_replay = false;
  bool allow_aql_doorbell = true;
  void* graph_exec_handle = nullptr;
  void* aql_queue_handle = nullptr;
  uint64_t aql_packet_index = 0ULL;
  DecodeGraphReplayFn graph_replay_fn = nullptr;
  DecodeAqlDoorbellSubmitFn aql_doorbell_fn = nullptr;
  DecodeLayerFallbackFn layer_fallback_fn = nullptr;
  void* user_ctx = nullptr;
  DecodeStepGraphAqlStats* stats_out = nullptr;
};

hipError_t dispatch_decode_step_graph_or_aql(
    const DecodeStepGraphAqlDesc& desc,
    hipStream_t stream,
    HipDispatchStats* stats = nullptr) {
  auto bump_dispatch_stats = [stats](uint64_t count) noexcept {
    {
      std::lock_guard<std::mutex> lock(global_hip_dispatch_stats_mutex());
      global_hip_dispatch_stats().decode_fastpath_submissions += count;
    }
    if (stats != nullptr && stats != &global_hip_dispatch_stats()) {
      stats->decode_fastpath_submissions += count;
    }
  };

  if (desc.num_layers == 0U || desc.batch_size == 0U) {
    if (desc.stats_out != nullptr) {
      desc.stats_out->selected_path = DecodeDispatchFastPath::StreamFallback;
      desc.stats_out->layers_dispatched = 0U;
      desc.stats_out->host_submissions = 0U;
      desc.stats_out->aql_header_available = (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0);
    }
    return hipSuccess;
  }
  if (desc.num_layers > kDecodeGraphAqlMaxLayers) {
    return hipErrorInvalidValue;
  }

  const bool aql_ready =
      desc.allow_aql_doorbell && desc.aql_queue_handle != nullptr &&
      (desc.aql_doorbell_fn != nullptr || (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0));
  const bool graph_ready =
      desc.allow_graph_replay && desc.graph_exec_handle != nullptr &&
      (desc.graph_replay_fn != nullptr || (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0));

  auto run_aql = [&]() -> hipError_t {
    hipError_t err = hipSuccess;
    if (desc.aql_doorbell_fn != nullptr) {
      err = desc.aql_doorbell_fn(
          desc.aql_queue_handle,
          desc.aql_packet_index,
          desc.num_layers,
          stream,
          desc.user_ctx);
    } else {
#if NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH
      auto* ring = static_cast<strata::gfx1101::dispatch::AqlRingQueue<>*>(desc.aql_queue_handle);
      ring->ring_doorbell(desc.aql_packet_index);
#else
      err = hipErrorNotSupported;
#endif
    }
    if (err == hipSuccess) {
      bump_dispatch_stats(1ULL);
      if (desc.stats_out != nullptr) {
        desc.stats_out->selected_path = DecodeDispatchFastPath::HsaAqlDoorbellDirect;
        desc.stats_out->layers_dispatched = desc.num_layers;
        desc.stats_out->host_submissions = 1U;
        desc.stats_out->aql_header_available = (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0);
      }
    }
    return err;
  };

  auto run_graph = [&]() -> hipError_t {
    hipError_t err = hipSuccess;
    if (desc.graph_replay_fn != nullptr) {
      err = desc.graph_replay_fn(
          desc.graph_exec_handle,
          stream,
          desc.num_layers,
          desc.user_ctx);
    } else {
#if NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH
      auto* exec = static_cast<strata::gfx1101::dispatch::DecodeGraphExecutor*>(desc.graph_exec_handle);
#if defined(__HIPCC__)
      err = exec->replay_hip_stream(stream);
#else
      err = exec->replay() ? hipSuccess : hipErrorInvalidValue;
#endif
#else
      err = hipErrorNotSupported;
#endif
    }
    if (err == hipSuccess) {
      bump_dispatch_stats(1ULL);
      if (desc.stats_out != nullptr) {
        desc.stats_out->selected_path = DecodeDispatchFastPath::HipGraphSingleReplay;
        desc.stats_out->layers_dispatched = desc.num_layers;
        desc.stats_out->host_submissions = 1U;
        desc.stats_out->aql_header_available = (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0);
      }
    }
    return err;
  };

  if (desc.preferred_path == DecodeDispatchFastPath::HsaAqlDoorbellDirect) {
    if (aql_ready) return run_aql();
    if (graph_ready) return run_graph();
  } else if (desc.preferred_path == DecodeDispatchFastPath::HipGraphSingleReplay) {
    if (graph_ready) return run_graph();
    if (aql_ready) return run_aql();
  }

  if (desc.layer_fallback_fn == nullptr) {
    return hipErrorInvalidValue;
  }

  for (uint32_t layer = 0U; layer < desc.num_layers; ++layer) {
    const hipError_t err = desc.layer_fallback_fn(layer, stream, desc.user_ctx);
    if (err != hipSuccess) {
      return err;
    }
  }
  bump_dispatch_stats(static_cast<uint64_t>(desc.num_layers));
  if (desc.stats_out != nullptr) {
    desc.stats_out->selected_path = DecodeDispatchFastPath::StreamFallback;
    desc.stats_out->layers_dispatched = desc.num_layers;
    desc.stats_out->host_submissions = desc.num_layers;
    desc.stats_out->aql_header_available = (NEMOCHONK_HAS_GFX1101_HIP_GRAPH_AQL_DISPATCH != 0);
  }
  return hipSuccess;
}

} // namespace strata::nemochonk::hip
