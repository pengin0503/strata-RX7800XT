#pragma once

#include "nemochonk_avx512_expert_dispatch.hpp"
#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#include "nemochonk_moe_scheduler.hpp"
#include "nemochonk_quant_codec.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <limits>
#include <initializer_list>
#include <span>
#include "strata/common/static_thread_pool.hpp"
#include <string>
#include <string_view>
#include <vector>

namespace strata::nemochonk {
namespace cpu { struct PackedGgufExpertPair; struct PackedGgufDenseFfnWeights; class PackedGgufCpuMatrixView; struct PackedGgufGdpWeights; struct PackedGgufDsaWeights; struct PackedGgufMoeWeights; }

// ============================================================================
// Model Dimensions (Production 95B-A7B AND Compact Synthetic Test Configs)
// ============================================================================

struct NemoChonkModelDims {
  // Core trunk dimensions
  uint32_t dim = kDim;                                         // 3072
  uint32_t hidden_dim = kHiddenDim;                            // 12288 (dense FFN)
  uint32_t vocab_size = kVocabSize;                            // 262144
  uint32_t max_position_embeddings = kMaxPositionEmbeddings;   // 1048576
  float rope_theta = kRopeTheta;                               // 10000.0f
  float rms_eps = 1.0e-6f;
  uint32_t wide_residuals = kWideResiduals;                    // 3
  float wide_residual_retention_init = kWideResidualRetentionInit; // 0.999f

  // 72-sublayer hybrid layout: 32 GDP + 8 DSA + 28 MoE + 4 Dense
  std::string hybrid_pattern = std::string(kHybridPattern);
  uint32_t num_sublayers = kNumSublayers;                      // 72
  uint32_t num_gdp_layers = kNumGdpLayers;                     // 32
  uint32_t num_dsa_layers = kNumDsaLayers;                     // 8
  uint32_t num_moe_layers = kNumMoeLayers;                     // 28
  uint32_t num_dense_layers = kNumDenseLayers;                 // 4

  // GDP (Linear Attention) parameters
  uint32_t gdp_num_qk_heads = kGdpNumQkHeads;                  // 24
  uint32_t gdp_num_v_heads = kGdpNumVHeads;                    // 24
  uint32_t gdp_qk_dim = kGdpQkDim;                             // 128
  uint32_t gdp_v_dim = kGdpVDim;                               // 64
  uint32_t gdp_conv_kernel = kGdpConvKernel;                   // 4
  uint32_t gdp_householder_order = kGdpHouseholderOrder;       // 3

  // DSA (Sparse-MQA Attention + FP8 Indexer) parameters
  uint32_t dsa_num_heads = kDsaNumHeads;                       // 16
  uint32_t dsa_num_kv_heads = kDsaNumKvHeads;                  // 1 (MQA)
  uint32_t dsa_head_dim = kDsaHeadDim;                         // 256
  uint32_t dsa_top_k = kDsaTopK;                               // 2048
  uint32_t dsa_indexer_heads = kDsaIndexerHeads;               // 4
  uint32_t dsa_indexer_head_dim = kDsaIndexerHeadDim;          // 128
  uint32_t dsa_page_size_tokens = 64U;

  // MoE (512 routed experts, top-10 + 1 shared expert, bottleneck latent)
  uint32_t moe_num_routed_experts = kMoeNumRoutedExperts;      // 512
  uint32_t moe_top_k = kMoeTopK;                               // 10
  uint32_t moe_num_shared_experts = kMoeNumSharedExperts;      // 1
  uint32_t moe_expert_hidden_dim = kMoeExpertHiddenDim;        // 4096
  uint32_t moe_expert_latent_dim = kMoeExpertLatentDim;        // 768
  float moe_routed_scale = kMoeRoutedScale;                    // 3.16f
  bool shortcut_moe_pos1 = kShortcutMoePos1;                   // true

  static NemoChonkModelDims production() { return NemoChonkModelDims{}; }

  // Compact synthetic configuration preserving the full 72-sublayer hybrid pattern
  // (32 GDP + 8 DSA + 28 MoE + 4 Dense) with small dimensions for fast CPU tests.
  static NemoChonkModelDims compact_synthetic(uint32_t max_ctx = 64U,
                                              uint32_t routed_experts = 16U) {
    NemoChonkModelDims d{};
    d.dim = 64U;
    d.hidden_dim = 128U;
    d.vocab_size = 128U;
    d.max_position_embeddings = max_ctx;
    d.rope_theta = kRopeTheta;
    d.rms_eps = 1.0e-6f;
    d.wide_residuals = kWideResiduals;
    d.wide_residual_retention_init = kWideResidualRetentionInit;

    d.hybrid_pattern = std::string(kHybridPattern);
    d.num_sublayers = kNumSublayers;
    d.num_gdp_layers = kNumGdpLayers;
    d.num_dsa_layers = kNumDsaLayers;
    d.num_moe_layers = kNumMoeLayers;
    d.num_dense_layers = kNumDenseLayers;

    d.gdp_num_qk_heads = 2U;
    d.gdp_num_v_heads = 2U;
    d.gdp_qk_dim = 16U;
    d.gdp_v_dim = 16U;
    d.gdp_conv_kernel = kGdpConvKernel;
    d.gdp_householder_order = kGdpHouseholderOrder;

    d.dsa_num_heads = 4U;
    d.dsa_num_kv_heads = kDsaNumKvHeads;
    d.dsa_head_dim = 32U;
    d.dsa_top_k = 8U;
    d.dsa_indexer_heads = kDsaIndexerHeads;
    d.dsa_indexer_head_dim = 16U;
    d.dsa_page_size_tokens = 16U;

    d.moe_num_routed_experts = routed_experts;
    d.moe_top_k = kMoeTopK;
    d.moe_num_shared_experts = kMoeNumSharedExperts;
    d.moe_expert_hidden_dim = 64U;
    d.moe_expert_latent_dim = 32U;
    d.moe_routed_scale = kMoeRoutedScale;
    d.shortcut_moe_pos1 = kShortcutMoePos1;
    return d;
  }

  bool validate(std::string* err = nullptr) const {
    auto fail = [&](const char* msg) {
      if (err) *err = msg;
      return false;
    };
    if (dim == 0U || hidden_dim == 0U || vocab_size == 0U) {
      return fail("dim, hidden_dim, and vocab_size must be non-zero");
    }
    if (max_position_embeddings == 0U || max_position_embeddings > kMaxPositionEmbeddings) {
      return fail("max_position_embeddings out of valid range (1..1048576)");
    }
    if (wide_residuals == 0U) {
      return fail("wide_residuals must be >= 1");
    }
    if (gdp_num_qk_heads == 0U || gdp_num_v_heads == 0U ||
        gdp_num_qk_heads != gdp_num_v_heads ||
        gdp_qk_dim == 0U || gdp_v_dim == 0U ||
        gdp_conv_kernel == 0U || gdp_householder_order == 0U) {
      return fail("invalid GDP linear-attention dimensions");
    }
    if (dsa_num_heads == 0U || dsa_num_kv_heads != 1U ||
        dsa_head_dim == 0U || (dsa_head_dim % 2U) != 0U ||
        dsa_top_k == 0U || dsa_indexer_heads == 0U || dsa_indexer_head_dim == 0U ||
        dsa_page_size_tokens == 0U) {
      return fail("invalid DSA sparse-MQA dimensions");
    }
    if (moe_num_routed_experts < moe_top_k || moe_top_k == 0U ||
        moe_num_routed_experts > kMoeNumRoutedExperts ||
        moe_expert_hidden_dim == 0U || moe_expert_latent_dim == 0U) {
      return fail("invalid MoE dimensions");
    }

    // Check only physical integer/addressability bounds, not arbitrary
    // architecture names or model-size limits. The current CPU operator
    // APIs express rows/columns in uint32_t and allocate float arrays.
    auto fits=[](std::initializer_list<uint32_t> factors,uint64_t limit) {
      uint64_t value=1;
      for(uint32_t f:factors) {
        if(!f||value>limit/f)return false;
        value*=f;
      }
      return true;
    };
    constexpr uint64_t projection_limit=std::numeric_limits<uint32_t>::max();
    constexpr uint64_t float_limit=std::numeric_limits<size_t>::max()/sizeof(float);
    if(!fits({gdp_num_qk_heads,gdp_qk_dim},projection_limit)||
       !fits({gdp_num_qk_heads,gdp_householder_order,gdp_qk_dim},projection_limit)||
       !fits({gdp_num_v_heads,gdp_householder_order,gdp_v_dim},projection_limit)||
       !fits({gdp_num_v_heads,gdp_householder_order},projection_limit)||
       !fits({gdp_num_v_heads,gdp_v_dim},projection_limit)||
       !fits({dsa_num_heads,dsa_head_dim},projection_limit)||
       !fits({dsa_indexer_heads,dsa_indexer_head_dim},projection_limit)||
       !fits({gdp_num_v_heads,gdp_v_dim,gdp_qk_dim},float_limit)||
       !fits({dim,gdp_conv_kernel},float_limit)||
       !fits({wide_residuals,dim},float_limit)||
       !fits({dim,hidden_dim},float_limit)||
       !fits({dim,vocab_size},float_limit)||
       !fits({dim,moe_expert_latent_dim},float_limit)||
       !fits({moe_expert_hidden_dim,moe_expert_latent_dim},float_limit)||
       !fits({dim,gdp_num_qk_heads,gdp_householder_order,gdp_qk_dim},float_limit)||
       !fits({dim,gdp_num_v_heads,gdp_householder_order,gdp_v_dim},float_limit)||
       !fits({dim,dsa_num_heads,dsa_head_dim},float_limit)||
       !fits({dim,dsa_indexer_heads,dsa_indexer_head_dim},float_limit))
      return fail("model geometry exceeds physical projection/address extent");

    uint32_t c_gdp = 0U;
    uint32_t c_dsa = 0U;
    uint32_t c_moe = 0U;
    uint32_t c_dense = 0U;
    for (char c : hybrid_pattern) {
      switch (c) {
        case 'M': ++c_gdp; break;
        case '*': ++c_dsa; break;
        case 'E': ++c_moe; break;
        case '-': ++c_dense; break;
        default: return fail("invalid character in hybrid_pattern");
      }
    }
    if (hybrid_pattern.size() != num_sublayers ||
        c_gdp != num_gdp_layers || c_dsa != num_dsa_layers ||
        c_moe != num_moe_layers || c_dense != num_dense_layers) {
      return fail("hybrid_pattern layer counts do not match declared sublayer counts");
    }
    if (!std::isfinite(rms_eps) || rms_eps <= 0.0f) {
      return fail("rms_eps must be finite and > 0");
    }
    if (!std::isfinite(rope_theta) || rope_theta <= 0.0f) {
      return fail("rope_theta must be finite and > 0");
    }
    if (!std::isfinite(wide_residual_retention_init)) {
      return fail("wide_residual_retention_init must be finite");
    }
    if (!std::isfinite(moe_routed_scale)) {
      return fail("moe_routed_scale must be finite");
    }
    return true;
  }
};

// ============================================================================
// Backend Options, Diagnostics, Weight Views & State Snapshot
// ============================================================================

struct NemoChonkBackendOpts {
  uint32_t max_context_tokens = 2048U;       // Clamped to dims.max_position_embeddings
  uint32_t vram_hot_experts_per_layer = 32U; // Hot-tier capacity for ZeroSsdExpertTierCache
  uint32_t cpu_threads = 0U;                 // 0 = auto
  bool fp8_dsa_kv = true;                    // True: OCP FP8 E4M3FN KV + Indexer cache
  bool decaying_expert_heat = false;
};

struct NemoChonkBackendStats {
  uint32_t current_seq_len = 0U;
  uint32_t max_context_tokens = 0U;
  uint64_t gdp_state_bytes = 0ULL;
  uint64_t dsa_kv_allocated_bytes = 0ULL;
  uint64_t moe_vram_hits = 0ULL;
  uint64_t moe_ram_hits = 0ULL;
  uint64_t append_checkpoint_bytes=0;
  uint64_t packed_parallel_dispatches=0;
  uint64_t packed_parallel_fallbacks=0;
  const char* active_simd_isa = "scalar";
};

// Weights for one GDP linear-attention sublayer step.
struct GdpStepWeights {
  const float* conv_weight = nullptr;   // [dim, gdp_conv_kernel]
  const float* conv_bias = nullptr;     // [dim] (optional)
  bool conv_apply_silu = true;

  const float* w_q = nullptr;           // [gdp_num_qk_heads * gdp_qk_dim, dim]
  const float* w_k_h3 = nullptr;        // [gdp_num_qk_heads * gdp_householder_order * gdp_qk_dim, dim]
  const float* w_v_h3 = nullptr;        // [gdp_num_v_heads * gdp_householder_order * gdp_v_dim, dim]
  const float* w_beta_h3 = nullptr;     // [gdp_num_v_heads * gdp_householder_order, dim]
  const float* w_decay = nullptr;       // [gdp_num_v_heads, dim]
  const float* decay_scale = nullptr;   // [gdp_num_v_heads] (optional; defaults to 1.0f)
  const float* w_z_gate = nullptr;      // [gdp_num_v_heads * gdp_v_dim, dim]
  const float* rms_weight = nullptr;    // [gdp_v_dim] (optional; defaults to 1.0f)
  const float* w_out = nullptr;         // [dim, gdp_num_v_heads * gdp_v_dim]
  float rms_eps = 1.0e-6f;
  const cpu::PackedGgufGdpWeights* packed_wire=nullptr;
};

// Weights for one DSA sparse-MQA sublayer step (single KV head + FP8 indexer).
struct DsaStepWeights {
  const float* w_q = nullptr;              // [dsa_num_heads * dsa_head_dim, dim]
  const float* w_k = nullptr;              // [dsa_head_dim, dim] (n_kv_heads == 1)
  const float* w_v = nullptr;              // [dsa_head_dim, dim] (n_kv_heads == 1)
  const float* w_o = nullptr;              // [dim, dsa_num_heads * dsa_head_dim]
  const float* w_idx_q = nullptr;          // [dsa_indexer_heads * dsa_indexer_head_dim, dim]
  const float* w_idx_k = nullptr;          // [dsa_indexer_head_dim, dim]
  const float* idx_head_weights = nullptr; // [dsa_indexer_heads] (optional; defaults to 1.0f)
  float sm_scale = 0.0f;                   // 0 => 1 / sqrt(dsa_head_dim)
  bool indexer_use_relu = true;
  bool apply_rope = true;
  const cpu::PackedGgufDsaWeights* packed_wire=nullptr;
};

struct DsaStepDiagnostics {
  uint32_t seq_len = 0U;
  uint32_t selected_count = 0U;
  std::vector<uint32_t> selected_positions;
};

// Weights for one 512-expert Top-10 Bottleneck MoE sublayer step.
struct MoeStepWeights {
  const float* w_router = nullptr;                   // [num_routed_experts, dim]
  const float* router_load_balance_bias = nullptr;   // [num_routed_experts] (optional)
  const float* w_latent_down = nullptr;              // [moe_expert_latent_dim, dim]
  const float* w_latent_up = nullptr;                // [dim, moe_expert_latent_dim]

  std::string_view hot_expert_codec = "MXFP4";       // Codec in ExpertDequantDotRegistry
  std::string_view cold_expert_codec = "MXFP4";      // Codec in ExpertDequantDotRegistry
  const cpu::BottleneckExpertWeights* routed_experts = nullptr; // [num_routed_experts]
  uint32_t num_routed_experts = 0U;                  // 0 => dims.moe_num_routed_experts

  // 1 always-active shared expert (optional if nullptr)
  const float* w_shared_up = nullptr;                // [shared_hidden_dim, dim]
  const float* w_shared_down = nullptr;              // [dim, shared_hidden_dim]
  uint32_t shared_hidden_dim = 0U;                   // 0 => dims.moe_expert_hidden_dim

  // Shortcut-MoE residual stream (shortcut_moe_pos1)
  const float* shortcut_residual = nullptr;          // [dim] (optional)
  bool apply_shortcut_moe_pos1 = kShortcutMoePos1;
  float routed_scale = kMoeRoutedScale;
  uint32_t promote_threshold = 2U;
  // Explicit resident wire-decoded CPU experts; each up/down tensor may
  // have a different real GGUF format. Never treat these as GPU transfers.
  std::span<const cpu::PackedGgufExpertPair> packed_cpu_experts{};
  const cpu::PackedGgufMoeWeights* packed_wire=nullptr;

};

struct MoeStepDiagnostics {
  std::array<RoutedExpertPick, kMoeTopK> picks{};
  uint32_t num_picks = 0U;
  uint32_t vram_hits = 0U;
  uint32_t ram_hits = 0U;
};

// Weights for one Dense FFN sublayer step (4 dense sublayers in the 72-sublayer trunk).
struct DenseFfnWeights {
  const float* w_up = nullptr;    // [hidden_dim, dim]
  const float* w_down = nullptr;  // [dim, hidden_dim]
  const float* w_gate = nullptr;  // [hidden_dim, dim] (optional gated SqReLU path)
  const cpu::PackedGgufDenseFfnWeights* packed_wire=nullptr;
};

// Complete bit-exact backend state snapshot for MTP speculative partial rollback
// and prefix-cache reuse (captures all GDP recurrent/conv4 states + all DSA FP8 KV/indexer caches).
struct NemoChonkStateSnapshot {
  bool valid = false;
  bool fp8_dsa_kv = true;
  uint32_t seq_len = 0U;
  uint64_t state_epoch = 0ULL;

  // Per-GDP-layer states
  std::vector<std::vector<float>> gdp_conv_states;
  std::vector<std::vector<float>> gdp_recurrent_states;

  // Per-DSA-layer FP8 KV + Indexer cache (exact prefix up to dsa_layer_seq_lens[l])
  std::vector<uint32_t> dsa_layer_seq_lens;
  std::vector<std::vector<uint8_t>> dsa_k_fp8;
  std::vector<std::vector<uint8_t>> dsa_v_fp8;
  std::vector<std::vector<uint8_t>> dsa_idx_k_fp8;
  std::vector<std::vector<float>> dsa_k_scales;
  std::vector<std::vector<float>> dsa_v_scales;
  std::vector<std::vector<float>> dsa_idx_k_scales;
  // FP32 stores the same live rows, without generating a second quantized image.
  std::vector<std::vector<float>> dsa_k_f32, dsa_v_f32, dsa_idx_k_f32;
};

// ============================================================================
// Unified Compute Backend Interface (INemoChonkBackend)
// ============================================================================

class INemoChonkBackend {
 public:
  virtual ~INemoChonkBackend() = default;

  virtual const char* backend_name() const noexcept = 0;
  virtual std::string device_info() const = 0;
  virtual NemoChonkBackendStats stats() const = 0;

  virtual bool init(const NemoChonkModelDims& dims,
                    const NemoChonkBackendOpts& opts,
                    std::string* err = nullptr) = 0;
  virtual const NemoChonkModelDims& dims() const noexcept = 0;
  virtual void reset_state() = 0;
  virtual uint32_t current_seq_len() const noexcept = 0;

  // Pluggable quantization registries (allows registering future quant codecs at runtime).
  virtual cpu::ExpertDequantDotRegistry& expert_dot_registry() noexcept = 0;
  virtual const cpu::ExpertDequantDotRegistry& expert_dot_registry() const noexcept = 0;
  virtual QuantCodecRegistry& quant_codec_registry() noexcept = 0;
  virtual const QuantCodecRegistry& quant_codec_registry() const noexcept = 0;
  virtual const ZeroSsdExpertTierCache* moe_tier_cache(uint32_t moe_layer_idx) const noexcept = 0;

  // Core architectural operators
  virtual bool rmsnorm(const float* x,
                       const float* weight,
                       float* out,
                       uint32_t n,
                       float eps) = 0;

  virtual bool rope_apply(float* vec,
                          uint32_t num_heads,
                          uint32_t head_dim,
                          uint32_t pos,
                          float theta = kRopeTheta) = 0;

  virtual bool gdp_linear_step(uint32_t gdp_layer_idx,
                               const float* x_in,
                               const GdpStepWeights& weights,
                               float* y_out) = 0;

  virtual bool dsa_sparse_mqa_step(uint32_t dsa_layer_idx,
                                   uint32_t pos,
                                   const float* x_in,
                                   const DsaStepWeights& weights,
                                   float* y_out,
                                   DsaStepDiagnostics* diag_out = nullptr) = 0;

  virtual bool moe_512_top10_step(uint32_t moe_layer_idx,
                                  const float* x_in,
                                  const MoeStepWeights& weights,
                                  float* y_out,
                                  MoeStepDiagnostics* diag_out = nullptr) = 0;

  virtual bool dense_ffn_step(const float* x_in,
                              const DenseFfnWeights& weights,
                              float* y_out) = 0;

  // Wide residual mixing across `num_streams` (default 3) residual streams with retention init 0.999.
  // streams_flat: [num_streams, dim] updated in-place.
  // mix_matrix: optional [num_streams, num_streams] row-major (nullptr => default retention 0.999).
  // inject_weights: optional [num_streams] (nullptr => 1.0f on stream 0, 0.0f on others).
  virtual bool wide_residual_mix(float* streams_flat,
                                 uint32_t num_streams,
                                 const float* sublayer_out,
                                 const float* mix_matrix,
                                 const float* inject_weights,
                                 uint32_t dim) = 0;

  virtual bool lm_head_logits(const float* hidden_in,
                              const float* lm_head_weight,
                              const float* lm_head_bias,
                              float* logits_out,
                              uint32_t vocab_size = 0U) = 0;

  // Bit-exact state checkpointing for MTP speculative rollback and prefix cache.
  virtual bool snapshot_state(NemoChonkStateSnapshot& out) const = 0;
  virtual bool restore_state(const NemoChonkStateSnapshot& snap) = 0;
  // Optional append-only speculative transaction: an implementation may
  // retain existing KV rows and copy only the recurrent state. Full
  // snapshots remain the explicit general branch/overwrite mechanism.
  virtual bool supports_append_checkpoint() const noexcept {return false;}
  virtual bool begin_append_checkpoint() {return false;}
  virtual bool rollback_append_checkpoint() {return false;}
  virtual bool commit_append_checkpoint() {return false;}
  virtual bool release_append_checkpoint_storage() noexcept {return false;}

};

// ============================================================================
// CPU Reference / Zen-5 AVX-512 Implementation (CpuNemoChonkBackend)
// ============================================================================

class CpuNemoChonkBackend final : public INemoChonkBackend {
 public:
  CpuNemoChonkBackend() = default;
  ~CpuNemoChonkBackend() override = default;

  const char* backend_name() const noexcept override;
  std::string device_info() const override;
  NemoChonkBackendStats stats() const override;

  bool init(const NemoChonkModelDims& dims,
            const NemoChonkBackendOpts& opts,
            std::string* err = nullptr) override;
  const NemoChonkModelDims& dims() const noexcept override;
  void reset_state() override;
  uint32_t current_seq_len() const noexcept override;

  cpu::ExpertDequantDotRegistry& expert_dot_registry() noexcept override;
  const cpu::ExpertDequantDotRegistry& expert_dot_registry() const noexcept override;
  QuantCodecRegistry& quant_codec_registry() noexcept override;
  const QuantCodecRegistry& quant_codec_registry() const noexcept override;
  const ZeroSsdExpertTierCache* moe_tier_cache(uint32_t moe_layer_idx) const noexcept override;

  bool rmsnorm(const float* x,
               const float* weight,
               float* out,
               uint32_t n,
               float eps) override;

  bool rope_apply(float* vec,
                  uint32_t num_heads,
                  uint32_t head_dim,
                  uint32_t pos,
                  float theta = kRopeTheta) override;

  bool gdp_linear_step(uint32_t gdp_layer_idx,
                       const float* x_in,
                       const GdpStepWeights& weights,
                       float* y_out) override;

  bool dsa_sparse_mqa_step(uint32_t dsa_layer_idx,
                           uint32_t pos,
                           const float* x_in,
                           const DsaStepWeights& weights,
                           float* y_out,
                           DsaStepDiagnostics* diag_out = nullptr) override;

  bool moe_512_top10_step(uint32_t moe_layer_idx,
                          const float* x_in,
                          const MoeStepWeights& weights,
                          float* y_out,
                          MoeStepDiagnostics* diag_out = nullptr) override;

  bool dense_ffn_step(const float* x_in,
                      const DenseFfnWeights& weights,
                      float* y_out) override;

  // Ordered causal token tile: projection rows are shared, recurrence remains serial.
  bool gdp_linear_batch(uint32_t layer,std::span<const float> inputs,const GdpStepWeights& weights,
                        std::span<float> outputs);
  bool dsa_sparse_mqa_batch(uint32_t layer,uint32_t pos,std::span<const float> inputs,
                            const DsaStepWeights& weights,std::span<float> outputs);
  bool moe_512_top10_batch(uint32_t layer,std::span<const float> inputs,const MoeStepWeights& weights,
                          std::span<const float> shortcuts,std::span<float> outputs);
  bool dense_ffn_batch(std::span<const float> inputs,const DenseFfnWeights& weights,
                       std::span<float> outputs);

  bool wide_residual_mix(float* streams_flat,
                         uint32_t num_streams,
                         const float* sublayer_out,
                         const float* mix_matrix,
                         const float* inject_weights,
                         uint32_t dim) override;

  bool lm_head_logits(const float* hidden_in,
                      const float* lm_head_weight,
                      const float* lm_head_bias,
                      float* logits_out,
                      uint32_t vocab_size = 0U) override;

  // Explicit CPU resident-wire output head path, not an automatic fallback.
  bool lm_head_logits_packed(std::span<const float> hidden_in,
                             const cpu::PackedGgufCpuMatrixView& lm_head_weight,
                             std::span<const float> lm_head_bias,
                             std::span<float> logits_out);

  bool lm_head_logits_packed_batch(std::span<const float> hidden_tokens,
                                   const cpu::PackedGgufCpuMatrixView& lm_head_weight,
                                   std::span<const float> lm_head_bias,
                                   std::span<float> logits_tokens);

  bool snapshot_state(NemoChonkStateSnapshot& out) const override;
  bool restore_state(const NemoChonkStateSnapshot& snap) override;
  bool supports_append_checkpoint() const noexcept override {return true;}
  bool begin_append_checkpoint() override;
  bool rollback_append_checkpoint() override;
  bool commit_append_checkpoint() override;
  bool release_append_checkpoint_storage() noexcept override;


 private:
  bool moe_step_routed(uint32_t,const float*,const MoeStepWeights&,float*,MoeStepDiagnostics*,
                       const std::array<RoutedExpertPick,kMoeTopK>* preselected);
  struct GdpLayerState {
    std::vector<float> conv_state;      // [dim * gdp_conv_kernel]
    std::vector<float> recurrent_state; // [gdp_num_v_heads * gdp_v_dim * gdp_qk_dim]
  };

  void gdp_recurrence(GdpLayerState&,const GdpStepWeights&,
                      std::span<const float> q,std::span<const float> k,
                      std::span<const float> v,std::span<const float> beta,
                      std::span<const float> decay,std::span<const float> z,
                      std::span<float> heads);
  std::array<std::vector<float>,8> scratch_gdp_batch_;
  std::vector<float> scratch_dense_hidden_batch_,scratch_dense_gate_batch_;

  struct DsaLayerKvCache {
    uint32_t seq_len = 0U;
    uint32_t allocated_rows = 0U;
    // Generated projections are finite. A full restored external snapshot
    // may contain non-finite values; preserve its bytes and guard on read.
    bool k_f32_finite=true,v_f32_finite=true,idx_f32_finite=true;
    std::vector<uint8_t> k_fp8;      // [max_ctx * dsa_head_dim]
    std::vector<uint8_t> v_fp8;      // [max_ctx * dsa_head_dim]
    std::vector<uint8_t> idx_k_fp8;  // [max_ctx * dsa_indexer_head_dim]
    std::vector<float> k_scales;     // [max_ctx]
    std::vector<float> v_scales;     // [max_ctx]
    std::vector<float> idx_k_scales; // [max_ctx]
    std::vector<float> k_f32;        // [max_ctx * dsa_head_dim] when fp8_dsa_kv == false
    std::vector<float> v_f32;        // [max_ctx * dsa_head_dim] when fp8_dsa_kv == false
    std::vector<float> idx_k_f32;    // [max_ctx * dsa_indexer_head_dim] when fp8_dsa_kv == false
  };

  bool dsa_attention(DsaLayerKvCache&,uint32_t pos,const DsaStepWeights&,
                     std::span<float> q,std::span<float> k,std::span<const float> v,
                     std::span<const float> iq,std::span<const float> ik,std::span<float> heads,
                     bool& score_indexer,size_t compact_iq_stride=0);
  std::array<std::vector<float>,6> scratch_dsa_batch_;


  bool initialized_ = false;
  NemoChonkModelDims dims_{};
  NemoChonkBackendOpts opts_{};
  uint32_t max_ctx_ = 0U;
  uint32_t seq_len_ = 0U;
  uint64_t state_epoch_ = 0ULL;
  uint64_t packed_cpu_expert_reads_=0;

  cpu::ExpertDequantDotRegistry dot_registry_{};
  QuantCodecRegistry quant_registry_{};

  std::vector<GdpLayerState> gdp_states_;
  // Copy before first mutation of a marked layer, never on a read-only mark.
  bool preserve_gdp_layer(uint32_t);
  std::vector<GdpLayerState> append_saved_gdp_;
  std::vector<uint8_t> append_saved_mask_;
  std::vector<uint32_t> scratch_gdp_live_;
  std::vector<uint32_t> append_saved_lengths_;
  uint32_t append_saved_seq_len_=0;
  uint64_t append_saved_epoch_=0;
  bool append_checkpoint_active_=false;
  std::vector<DsaLayerKvCache> dsa_kv_;
  std::vector<ZeroSsdExpertTierCache> moe_tier_caches_;

  // Reusable scratch buffers (zero heap churn during steady-state decode)
  std::vector<float> scratch_conv_out_;
  std::vector<float> scratch_q_;
  std::vector<float> scratch_k_h3_;
  std::vector<float> scratch_v_h3_;
  std::vector<float> scratch_beta_h3_;
  std::vector<float> scratch_decay_;
  std::vector<float> scratch_z_gate_;
  std::vector<float> scratch_gdp_heads_;
  std::vector<float> scratch_dsa_q_;
  std::vector<float> scratch_dsa_k_;
  std::vector<float> scratch_dsa_v_;
  std::vector<float> scratch_dsa_idx_q_;
  std::vector<float> scratch_dsa_idx_k_;
  DsaScoreFrontier scratch_dsa_frontier_;
  std::vector<float> scratch_dsa_index_weights_;
  std::vector<float> scratch_dsa_attn_;
  std::vector<float> scratch_moe_logits_;
  std::vector<float> scratch_moe_latent_in_;
  std::vector<float> scratch_moe_latent_accum_;
  std::vector<float> scratch_moe_expert_out_;
  std::vector<float> scratch_moe_hidden_;
  std::vector<float> scratch_wire_row_;
  struct alignas(64) PackedWorkerScratch {
    std::vector<float> hidden,row,latent;
  };
  std::unique_ptr<strata::common::StaticThreadPool> packed_expert_pool_;
  std::vector<PackedWorkerScratch> packed_worker_scratch_;
  std::vector<float> packed_pick_outputs_;
  size_t packed_pick_stride_=0;
  uint64_t packed_parallel_dispatches_=0,packed_parallel_fallbacks_=0;
  bool run_parallel_packed_experts(const MoeStepWeights&,const std::array<RoutedExpertPick,kMoeTopK>&,
                                   uint32_t top_k,uint32_t latent,uint32_t hidden);
  std::array<std::vector<float>,7> scratch_moe_batch_;
  std::vector<std::array<RoutedExpertPick,kMoeTopK>> scratch_moe_batch_picks_;
  std::vector<size_t> scratch_moe_batch_routes_;
  std::vector<float> scratch_moe_shared_hidden_;
  std::vector<float> scratch_moe_shared_out_;
  std::vector<float> scratch_moe_routed_out_;
  std::vector<float> scratch_dense_hidden_;
  std::vector<float> scratch_dense_gate_;
  std::vector<float> scratch_wide_inputs_;
  std::vector<float> scratch_wide_coeffs_;
  std::vector<float> scratch_wide_inject_;
  std::vector<float> scratch_wide_update_;
  std::vector<float> scratch_gdp_k_hat_;
  std::vector<float> scratch_gdp_beta_;
  std::vector<float> scratch_gdp_o_vec_;
  std::vector<float> scratch_dsa_idx_k_deq_;
  std::vector<float> scratch_dsa_k_deq_;
  std::vector<float> scratch_dsa_attn_logits_;
  std::vector<float> scratch_dsa_v_deq_;
  std::vector<float> scratch_dsa_max_logits_;
  std::vector<float> scratch_dsa_inv_sum_;
  std::vector<uint32_t> scratch_dsa_active_index_heads_;
  std::vector<uint32_t> scratch_dsa_selected_;
  uint32_t rope_cache_head_dim_ = 0U;
  uint32_t rope_cache_pos_ = 0U;
  float rope_cache_theta_ = 0.0f;
  bool rope_cache_valid_ = false;
  std::vector<double> rope_cache_freq_;
  std::vector<float> rope_cache_cos_, rope_cache_sin_;
  int rope_cache_rounding_=0;
  uint32_t rope_tile_start_=0,rope_tile_count_=0;
  std::vector<float> rope_tile_cos_,rope_tile_sin_;
  void prepare_rope_frequency(uint32_t head_dim,float theta);
  void prepare_rope_tile(uint32_t pos,uint32_t count,uint32_t head_dim,float theta);
  bool ensure_dsa_rows(DsaLayerKvCache& cache, uint32_t needed);
};

std::unique_ptr<INemoChonkBackend> make_cpu_backend();

} // namespace strata::nemochonk
