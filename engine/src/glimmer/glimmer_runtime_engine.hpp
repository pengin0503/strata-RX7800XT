#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Unified End-to-End Inference Engine & Backend API
//
// Wires together:
//   - IGlimmerBackend + GlimmerCpuBackend (fully executable on CPU for tests &
//     fallback) + GlimmerHipBackend (#ifdef STRATA_ENABLE_HIP launch facade)
//   - Full Glimmer 1.5 block forward pass:
//       Pre-Attn Centered RMSNorm (+1.0, 1e-5) -> Q/K/V/Gate + QK-Norm &
//       Local-only NeoX RoPE (Global layers are NoPE) -> 16:1 GQA + sigmoid
//       gate -> O-proj -> Post-Attn Centered RMSNorm (+1.0, 1e-8) -> Residual
//       -> Pre-FFN Centered RMSNorm -> SwiGLU (gate/up/down) -> Post-FFN
//       Centered RMSNorm + Control Vector + DFlash-2 Hook Capture -> Residual
//       -> Final Output RMSNorm (0.0 shift) -> LM Head + 20.0 tanh softcap
//   - LoRA & Control Vector indirect hooks + DFlash-2 lossless CoW verify loop
//   - HIP Graph zero-recapture state planner + StreamingTokenCallback bridge
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_control_vector.hpp"
#include "glimmer_cpu_backend.hpp"
#include "glimmer_dflash2_speculative.hpp"
#include "glimmer_hip_graph_plan.hpp"
#include "glimmer_hybrid_kv_cache.hpp"
#include "glimmer_lora_adapter.hpp"
#include "glimmer_weight_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace strata::glimmer::runtime {

// ============================================================================
// Layer & Model Weight Views (Tiny or Full 52-Layer FP32/Quantized)
// ============================================================================
struct GlimmerLayerWeightsF32 {
  std::vector<float> attn_norm_w;       // [H]
  std::vector<float> post_attn_norm_w;  // [H]
  std::vector<float> ffn_norm_w;        // [H]
  std::vector<float> post_ffn_norm_w;   // [H]
  std::vector<float> w_q;               // [QDim, H]
  std::vector<float> w_k;               // [KvDim, H]
  std::vector<float> w_v;               // [KvDim, H]
  std::vector<float> w_gate;            // [QDim, H]
  std::vector<float> w_o;               // [H, QDim]
  std::vector<float> w_ffn_gate;        // [I, H]
  std::vector<float> w_ffn_up;          // [I, H]
  std::vector<float> w_ffn_down;        // [H, I]
};

struct GlimmerModelWeightsF32 {
  GlimmerConfig cfg{};
  std::vector<float> tok_embeddings;  // [V, H]
  std::vector<float> output_norm_w;   // [H]
  std::vector<float> lm_head;         // [V, H]
  std::vector<GlimmerLayerWeightsF32> layers;

  [[nodiscard]] bool valid(std::string* err = nullptr) const {
    if (!cfg.validate(err)) return false;
    const size_t h = cfg.hidden_size;
    const size_t i_dim = cfg.intermediate_size;
    const size_t q_dim = static_cast<size_t>(cfg.num_q_heads) * cfg.head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
    const size_t v = cfg.vocab_size;
    if (layers.size() != cfg.num_layers) {
      if (err) *err = "layer count mismatch";
      return false;
    }
    if (tok_embeddings.size() != v * h || output_norm_w.size() != h || lm_head.size() != v * h) {
      if (err) *err = "embedding / lm_head shape mismatch";
      return false;
    }
    for (const auto& lw : layers) {
      if (lw.attn_norm_w.size() != h || lw.post_attn_norm_w.size() != h ||
          lw.ffn_norm_w.size() != h || lw.post_ffn_norm_w.size() != h ||
          lw.w_q.size() != q_dim * h || lw.w_k.size() != kv_dim * h ||
          lw.w_v.size() != kv_dim * h || lw.w_gate.size() != q_dim * h ||
          lw.w_o.size() != h * q_dim || lw.w_ffn_gate.size() != i_dim * h ||
          lw.w_ffn_up.size() != i_dim * h || lw.w_ffn_down.size() != h * i_dim) {
        if (err) *err = "layer weight tensor shape mismatch";
        return false;
      }
    }
    return true;
  }

  // Deterministic tiny synthetic Glimmer model for fast CPU end-to-end tests.
  [[nodiscard]] static GlimmerModelWeightsF32 make_tiny_synthetic(
      uint32_t num_layers = 4U,
      uint32_t hidden_size = 64U,
      uint32_t intermediate_size = 128U,
      uint32_t num_q_heads = 4U,
      uint32_t num_kv_heads = 2U,
      uint32_t head_dim = 32U,
      uint32_t vocab_size = 64U) {
    GlimmerModelWeightsF32 m{};
    m.cfg.num_layers = num_layers;
    m.cfg.hidden_size = hidden_size;
    m.cfg.intermediate_size = intermediate_size;
    m.cfg.num_q_heads = num_q_heads;
    m.cfg.num_kv_heads = num_kv_heads;
    m.cfg.head_dim = head_dim;
    m.cfg.vocab_size = vocab_size;
    m.cfg.swa_window = 64U;
    m.cfg.global_period = 4U;

    const size_t h = hidden_size;
    const size_t i_dim = intermediate_size;
    const size_t q_dim = static_cast<size_t>(num_q_heads) * head_dim;
    const size_t kv_dim = static_cast<size_t>(num_kv_heads) * head_dim;
    const size_t v = vocab_size;

    auto fill_det = [](std::vector<float>& dst, float scale, uint32_t seed) {
      uint32_t s = seed;
      for (float& x : dst) {
        s = s * 1664525U + 1013904223U;
        const float u = static_cast<float>((s >> 8U) & 0xFFFFU) / 32768.0f - 1.0f;
        x = u * scale;
      }
    };

    m.tok_embeddings.resize(v * h);
    m.output_norm_w.assign(h, 1.0f);
    m.lm_head.resize(v * h);
    fill_det(m.tok_embeddings, 0.25f, 11U);
    fill_det(m.lm_head, 0.20f, 29U);

    m.layers.resize(num_layers);
    for (uint32_t l = 0; l < num_layers; ++l) {
      auto& lw = m.layers[l];
      lw.attn_norm_w.assign(h, 0.0f);       // centered +1.0 -> 1.0
      lw.post_attn_norm_w.assign(h, 0.0f);  // centered +1.0 -> 1.0
      lw.ffn_norm_w.assign(h, 0.0f);
      lw.post_ffn_norm_w.assign(h, 0.0f);
      lw.w_q.resize(q_dim * h);
      lw.w_k.resize(kv_dim * h);
      lw.w_v.resize(kv_dim * h);
      lw.w_gate.resize(q_dim * h);
      lw.w_o.resize(h * q_dim);
      lw.w_ffn_gate.resize(i_dim * h);
      lw.w_ffn_up.resize(i_dim * h);
      lw.w_ffn_down.resize(h * i_dim);
      const uint32_t base = 100U + l * 31U;
      fill_det(lw.w_q, 0.08f, base + 1U);
      fill_det(lw.w_k, 0.08f, base + 2U);
      fill_det(lw.w_v, 0.08f, base + 3U);
      fill_det(lw.w_gate, 0.08f, base + 4U);
      fill_det(lw.w_o, 0.08f, base + 5U);
      fill_det(lw.w_ffn_gate, 0.08f, base + 6U);
      fill_det(lw.w_ffn_up, 0.08f, base + 7U);
      fill_det(lw.w_ffn_down, 0.08f, base + 8U);
    }
    return m;
  }
};

// ============================================================================
// Sampling & Streaming Interfaces
// ============================================================================
struct SamplingParams {
  float temperature = 0.0f;  // 0.0f => greedy argmax
  uint32_t top_k = 40U;
  float top_p = 0.95f;
  uint64_t seed = 0x5EED1234ULL;
};

struct GenerationRequest {
  std::vector<int32_t> prompt_tokens;
  uint32_t max_new_tokens = 32U;
  SamplingParams sampling{};
  bool enable_dflash2 = false;
  bool stop_on_eos_eot = true;
};

struct GenerationStats {
  uint32_t prompt_tokens = 0U;
  uint32_t generated_tokens = 0U;
  uint32_t dflash2_steps = 0U;
  uint32_t dflash2_drafted = 0U;
  uint32_t dflash2_accepted = 0U;
  uint32_t hip_graph_state_uploads = 0U;
  uint32_t hip_graph_recaptures = 0U;
  bool stopped_by_eos = false;
  bool stopped_by_eot = false;
  bool saw_eom_without_stop = false;
};

using StreamingTokenCallback = std::function<bool(int32_t token_id, uint32_t step_idx)>;

// ============================================================================
// DFlash-2 Drafter Interface (Pluggable for Tests & Real GGUF Drafter)
// ============================================================================
class IDFlash2Drafter {
 public:
  virtual ~IDFlash2Drafter() = default;
  virtual void draft_block(int32_t last_token,
                           uint32_t draft_len,
                           std::span<const float> hook_features,
                           std::vector<int32_t>& out_draft_tokens,
                           std::vector<float>& out_draft_probs) = 0;
};

// ============================================================================
// Backend Abstraction (CPU Reference + ROCm 10.2 HIP Launch Facade)
// ============================================================================
class IGlimmerBackend {
 public:
  virtual ~IGlimmerBackend() = default;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  virtual void reset_kv_cache() = 0;
  virtual bool forward_token(int32_t token_id,
                             uint32_t abs_pos,
                             std::span<float> out_logits,
                             const lora::LoraAdapterStack* lora_stack = nullptr,
                             const cvec::ControlVectorRuntime* cvec_rt = nullptr) = 0;
  [[nodiscard]] virtual uint32_t kv_seq_len() const noexcept = 0;
  virtual void rollback_kv_to(uint32_t new_seq_len) = 0;
  [[nodiscard]] virtual std::span<const float> last_hook_features() const noexcept = 0;
};

#ifdef STRATA_ENABLE_HIP
namespace hip_launch {
// Forward declarations for gfx1101 ROCm 10.2 HIP kernel launchers compiled in glimmer_hip.
bool launch_fused_gate_up_swiglu_iq3_xxs(const void* w_gate,
                                         const void* w_up,
                                         const void* x_q8_1,
                                         float* out,
                                         uint32_t n_out,
                                         uint32_t k_in,
                                         void* hip_stream) noexcept;
bool launch_global_flashdecode_kvstat(const void* q,
                                      const void* k_pages,
                                      const void* v_pages,
                                      const void* gate,
                                      float* out,
                                      uint32_t seq_len,
                                      uint32_t split_k,
                                      void* hip_stream) noexcept;
bool launch_swa_ring_flashdecode_gfx1101(const void* q_in,
                                         const void* gate_in,
                                         const void* k_ring_4096,
                                         const void* v_ring_4096,
                                         float* partial_out,
                                         float* partial_lse,
                                         void* out_fp16,
                                         uint32_t seq_len,
                                         uint32_t num_splits,
                                         void* hip_stream) noexcept;
bool launch_prefill_wmma_iq3_xxs_f16(const void* a_fp16,
                                     const void* w_iq3xxs,
                                     void* y_fp16,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     void* hip_stream) noexcept;
}  // namespace hip_launch
#endif

// ============================================================================
// GlimmerCpuBackend — Complete End-to-End CPU Reference Execution
// ============================================================================
class GlimmerCpuBackend final : public IGlimmerBackend {
 public:
  explicit GlimmerCpuBackend(GlimmerModelWeightsF32 weights)
      : weights_(std::move(weights)) {
    const size_t n_layers = weights_.cfg.num_layers;
    k_cache_.resize(n_layers);
    v_cache_.resize(n_layers);
    hook_features_.assign(
        static_cast<size_t>(DFlash2Config::kNumHookLayers) * weights_.cfg.hidden_size, 0.0f);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "glimmer-cpu-f32"; }

  void reset_kv_cache() override {
    for (auto& k : k_cache_) k.clear();
    for (auto& v : v_cache_) v.clear();
    seq_len_ = 0U;
  }

  void rollback_kv_to(uint32_t new_seq_len) override {
    if (new_seq_len >= seq_len_) return;
    const size_t kv_dim = static_cast<size_t>(weights_.cfg.num_kv_heads) * weights_.cfg.head_dim;
    const size_t target_elems = static_cast<size_t>(new_seq_len) * kv_dim;
    for (size_t l = 0; l < weights_.cfg.num_layers; ++l) {
      if (k_cache_[l].size() > target_elems) k_cache_[l].resize(target_elems);
      if (v_cache_[l].size() > target_elems) v_cache_[l].resize(target_elems);
    }
    seq_len_ = new_seq_len;
  }

  [[nodiscard]] uint32_t kv_seq_len() const noexcept override { return seq_len_; }
  [[nodiscard]] std::span<const float> last_hook_features() const noexcept override {
    return hook_features_;
  }
  [[nodiscard]] const GlimmerConfig& config() const noexcept { return weights_.cfg; }

  bool forward_token(int32_t token_id,
                     uint32_t abs_pos,
                     std::span<float> out_logits,
                     const lora::LoraAdapterStack* lora_stack = nullptr,
                     const cvec::ControlVectorRuntime* cvec_rt = nullptr) override {
    const auto& cfg = weights_.cfg;
    const size_t h = cfg.hidden_size;
    const size_t i_dim = cfg.intermediate_size;
    const size_t q_dim = static_cast<size_t>(cfg.num_q_heads) * cfg.head_dim;
    const size_t kv_dim = static_cast<size_t>(cfg.num_kv_heads) * cfg.head_dim;
    const size_t vocab = cfg.vocab_size;

    if (out_logits.size() != vocab) return false;
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab) return false;
    if (seq_len_ >= GlimmerConfig::kMaxContext) return false;
    const uint32_t tok = static_cast<uint32_t>(token_id);

    // Wave s11p38: reuse hoisted member scratch buffers (eliminates 14 heap allocs/token).
    auto ensure_zero = [](std::vector<float>& buf, size_t n) {
      if (buf.size() != n) buf.resize(n);
      std::fill(buf.begin(), buf.end(), 0.0f);
    };
    if (scratch_hidden_.size() != h) scratch_hidden_.resize(h);
    auto& hidden = scratch_hidden_;
    std::copy_n(weights_.tok_embeddings.data() + static_cast<size_t>(tok) * h, h, hidden.data());

    ensure_zero(scratch_x_norm_, h);
    ensure_zero(scratch_q_buf_, q_dim);
    ensure_zero(scratch_k_buf_, kv_dim);
    ensure_zero(scratch_v_buf_, kv_dim);
    ensure_zero(scratch_gate_buf_, q_dim);
    ensure_zero(scratch_attn_out_, q_dim);
    ensure_zero(scratch_o_out_, h);
    ensure_zero(scratch_o_norm_, h);
    ensure_zero(scratch_ffn_gate_, i_dim);
    ensure_zero(scratch_ffn_up_, i_dim);
    ensure_zero(scratch_ffn_mid_, i_dim);
    ensure_zero(scratch_ffn_down_, h);
    ensure_zero(scratch_ffn_norm_, h);
    auto& x_norm = scratch_x_norm_;
    auto& q_buf = scratch_q_buf_;
    auto& k_buf = scratch_k_buf_;
    auto& v_buf = scratch_v_buf_;
    auto& gate_buf = scratch_gate_buf_;
    auto& attn_out = scratch_attn_out_;
    auto& o_out = scratch_o_out_;
    auto& o_norm = scratch_o_norm_;
    auto& ffn_gate = scratch_ffn_gate_;
    auto& ffn_up = scratch_ffn_up_;
    auto& ffn_mid = scratch_ffn_mid_;
    auto& ffn_down = scratch_ffn_down_;
    auto& ffn_norm = scratch_ffn_norm_;

    const uint32_t next_seq_len = seq_len_ + 1U;

    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& lw = weights_.layers[l];
      const bool is_global = (cfg.global_period > 0U) && (((l + 1U) % cfg.global_period) == 0U);

      // 1. Pre-Attention Centered RMSNorm (+1.0, 1e-5)
      cpu::centered_rmsnorm(hidden, lw.attn_norm_w, x_norm, cfg.pre_norm_eps,
                            GlimmerConfig::kBlockNormWeightShift);

      // 2. Q / K / V / Gate Projections (+ optional LoRA if full hidden dim matches)
      cpu::matmul_f32(lw.w_q, x_norm, q_buf, q_dim, h);
      cpu::matmul_f32(lw.w_k, x_norm, k_buf, kv_dim, h);
      cpu::matmul_f32(lw.w_v, x_norm, v_buf, kv_dim, h);
      cpu::matmul_f32(lw.w_gate, x_norm, gate_buf, q_dim, h);

      if (lora_stack != nullptr && h == GlimmerConfig::kHiddenSize) {
        lora_stack->apply_single_cpu(l, lora::GlimmerLoraTarget::kAttnQ, 1U, x_norm.data(), q_buf.data());
        lora_stack->apply_single_cpu(l, lora::GlimmerLoraTarget::kAttnK, 1U, x_norm.data(), k_buf.data());
        lora_stack->apply_single_cpu(l, lora::GlimmerLoraTarget::kAttnV, 1U, x_norm.data(), v_buf.data());
        lora_stack->apply_single_cpu(l, lora::GlimmerLoraTarget::kAttnGate, 1U, x_norm.data(),
                                     gate_buf.data());
      }

      // 3. Per-head QK-Norm & Local-only NeoX RoPE (Global layers are strictly NoPE)
      const bool apply_rope = !is_global;
      for (uint32_t qh = 0; qh < cfg.num_q_heads; ++qh) {
        cpu::qk_norm_and_rope_head(
            std::span<float>(q_buf.data() + static_cast<size_t>(qh) * cfg.head_dim, cfg.head_dim),
            abs_pos, true, apply_rope, cfg.rope_theta_local, cfg.pre_norm_eps,
            GlimmerConfig::kQkScaleFactor);
      }
      for (uint32_t kvh = 0; kvh < cfg.num_kv_heads; ++kvh) {
        cpu::qk_norm_and_rope_head(
            std::span<float>(k_buf.data() + static_cast<size_t>(kvh) * cfg.head_dim, cfg.head_dim),
            abs_pos, false, apply_rope, cfg.rope_theta_local, cfg.pre_norm_eps,
            GlimmerConfig::kQkScaleFactor);
      }

      // Append K/V to per-layer cache
      k_cache_[l].insert(k_cache_[l].end(), k_buf.begin(), k_buf.end());
      v_cache_[l].insert(v_cache_[l].end(), v_buf.begin(), v_buf.end());

      // 4. Gated GQA Decode Attention (SWA window for local, full causal for global)
      cpu::gated_gqa_decode_f32(q_buf, k_cache_[l], v_cache_[l], gate_buf, attn_out,
                                next_seq_len, cfg.num_q_heads, cfg.num_kv_heads, cfg.head_dim,
                                is_global ? 0U : cfg.swa_window);

      // 5. O-Proj + Post-Attention Centered RMSNorm (+1.0, 1e-8) + Residual
      cpu::matmul_f32(lw.w_o, attn_out, o_out, h, q_dim);
      if (lora_stack != nullptr && h == GlimmerConfig::kHiddenSize) {
        lora_stack->apply_single_cpu(l, lora::GlimmerLoraTarget::kAttnOutput, 1U, attn_out.data(),
                                     o_out.data());
      }
      cpu::centered_rmsnorm(o_out, lw.post_attn_norm_w, o_norm, cfg.post_norm_eps,
                            GlimmerConfig::kBlockNormWeightShift);
      cpu::add_inplace_f32(hidden, o_norm);

      // 6. Pre-FFN Centered RMSNorm -> SwiGLU -> Down-Proj
      cpu::centered_rmsnorm(hidden, lw.ffn_norm_w, x_norm, cfg.pre_norm_eps,
                            GlimmerConfig::kBlockNormWeightShift);
      cpu::matmul_f32(lw.w_ffn_gate, x_norm, ffn_gate, i_dim, h);
      cpu::matmul_f32(lw.w_ffn_up, x_norm, ffn_up, i_dim, h);
      cpu::swiglu_f32(ffn_gate, ffn_up, ffn_mid);
      cpu::matmul_f32(lw.w_ffn_down, ffn_mid, ffn_down, h, i_dim);

      // 7. Post-FFN Centered RMSNorm + Residual (+ optional Control Vector)
      if (cvec_rt != nullptr && h == GlimmerConfig::kHiddenSize) {
        cvec_rt->apply_fused_post_ffw_norm_res_cpu_f32(l, hidden, ffn_down, lw.post_ffn_norm_w,
                                                       cfg.post_norm_eps,
                                                       GlimmerConfig::kBlockNormWeightShift);
      } else {
        cpu::centered_rmsnorm(ffn_down, lw.post_ffn_norm_w, ffn_norm, cfg.post_norm_eps,
                              GlimmerConfig::kBlockNormWeightShift);
        cpu::add_inplace_f32(hidden, ffn_norm);
      }

      // 8. DFlash-2 inline hook capture
      const int32_t hook_slot = dflash2::hook_slot_for_layer(l);
      if (hook_slot >= 0 && static_cast<uint32_t>(hook_slot) < DFlash2Config::kNumHookLayers) {
        std::copy_n(hidden.data(), h,
                    hook_features_.data() + static_cast<size_t>(hook_slot) * h);
      }
    }

    seq_len_ = next_seq_len;

    // 9. Final Output RMSNorm (weight_shift = 0.0) + LM Head + Softcap (20.0 * tanh(x * 0.25 / 20))
    cpu::centered_rmsnorm(hidden, weights_.output_norm_w, x_norm, cfg.pre_norm_eps,
                          GlimmerConfig::kOutputNormWeightShift);
    cpu::matmul_f32(weights_.lm_head, x_norm, out_logits, vocab, h);
    cpu::apply_final_logit_softcap(out_logits, cfg.output_multiplier, cfg.final_logit_softcap);
    return true;
  }

  [[nodiscard]] const GlimmerModelWeightsF32& weights() const noexcept { return weights_; }

 private:
  GlimmerModelWeightsF32 weights_;
  std::vector<std::vector<float>> k_cache_;
  std::vector<std::vector<float>> v_cache_;
  std::vector<float> hook_features_;
  uint32_t seq_len_ = 0U;
  std::vector<float> scratch_hidden_;
  std::vector<float> scratch_x_norm_;
  std::vector<float> scratch_q_buf_;
  std::vector<float> scratch_k_buf_;
  std::vector<float> scratch_v_buf_;
  std::vector<float> scratch_gate_buf_;
  std::vector<float> scratch_attn_out_;
  std::vector<float> scratch_o_out_;
  std::vector<float> scratch_o_norm_;
  std::vector<float> scratch_ffn_gate_;
  std::vector<float> scratch_ffn_up_;
  std::vector<float> scratch_ffn_mid_;
  std::vector<float> scratch_ffn_down_;
  std::vector<float> scratch_ffn_norm_;
};

// ============================================================================
// GlimmerInferenceEngine — Full Autoregressive + DFlash-2 Speculative Driver
// ============================================================================
class GlimmerInferenceEngine {
 public:
  explicit GlimmerInferenceEngine(std::shared_ptr<IGlimmerBackend> backend,
                                  uint32_t vocab_size)
      : backend_(std::move(backend)),
        vocab_size_(vocab_size),
        graph_planner_(16U, true) {}

  void set_lora_stack(const lora::LoraAdapterStack* stack) noexcept { lora_stack_ = stack; }
  void set_control_vector(const cvec::ControlVectorRuntime* cvec_rt) noexcept { cvec_rt_ = cvec_rt; }
  [[nodiscard]] uint32_t vocab_size() const noexcept { return vocab_size_; }

  void set_drafter(std::shared_ptr<IDFlash2Drafter> drafter) noexcept {
    drafter_ = std::move(drafter);
  }
  void set_adapter_epoch(uint64_t epoch) noexcept { adapter_epoch_.store(epoch, std::memory_order_release); }

  [[nodiscard]] static bool is_stop_token(int32_t tok) noexcept {
    // 200001 (<|end_of_text|>) and 200008 (<|eot|>) STOP; 200007 (<|eom|>) NEVER stops.
    return tok == GlimmerConfig::kEosTokenId || tok == GlimmerConfig::kEotTokenId;
  }

  [[nodiscard]] bool generate(const GenerationRequest& req,
                              std::vector<int32_t>& out_tokens,
                              GenerationStats& stats,
                              const StreamingTokenCallback& on_token = {}) {
    std::lock_guard<std::mutex> gen_lock(gen_mu_);
    out_tokens.clear();
    stats = GenerationStats{};
    if (!backend_ || vocab_size_ == 0U || req.prompt_tokens.empty()) return false;

    backend_->reset_kv_cache();
    std::vector<float> logits(vocab_size_, 0.0f);
    // Wave s11p38: hoisted DFlash-2 verify scratch (also removed unused probs alloc).
    std::vector<int32_t> draft_tokens_scratch;
    std::vector<float> draft_probs_scratch;
    std::vector<float> target_probs_flat_scratch;
    std::vector<std::span<const float>> target_spans_scratch;

    // 1. Prefill prompt tokens
    uint32_t pos = 0U;
    for (int32_t ptok : req.prompt_tokens) {
      if (!backend_->forward_token(ptok, pos, logits, lora_stack_, cvec_rt_)) return false;
      ++pos;
    }
    stats.prompt_tokens = static_cast<uint32_t>(req.prompt_tokens.size());

    uint64_t rng = req.sampling.seed;
    auto sample_from_logits = [&](std::span<const float> lg) -> int32_t {
      return cpu::sample_top_k_top_p(lg, req.sampling.temperature, req.sampling.top_k,
                                     req.sampling.top_p, rng);
    };

    int32_t next_tok = sample_from_logits(logits);

    // 2. Decode loop (AR or DFlash-2 lossless speculative verification)
    while (stats.generated_tokens < req.max_new_tokens) {
      // Emit current token
      if (next_tok == GlimmerConfig::kEomTokenId) {
        stats.saw_eom_without_stop = true;
      }
      if (req.stop_on_eos_eot && is_stop_token(next_tok)) {
        stats.stopped_by_eos = (next_tok == GlimmerConfig::kEosTokenId);
        stats.stopped_by_eot = (next_tok == GlimmerConfig::kEotTokenId);
        break;
      }

      out_tokens.push_back(next_tok);
      const uint32_t emitted_idx = stats.generated_tokens;
      ++stats.generated_tokens;
      if (on_token && !on_token(next_tok, emitted_idx)) {
        break;
      }
      if (stats.generated_tokens >= req.max_new_tokens) break;

      // Plan HIP Graph step (tracks zero-recapture adapter state uploads)
      graph::GlimmerGraphStepInput g_in{};
      g_in.is_dflash2_verify = (req.enable_dflash2 && drafter_ != nullptr);
      g_in.kv_seq_len = pos;
      g_in.pointer_signature = 0x51500001ULL;
      const auto g_plan = graph_planner_.plan_step(g_in, adapter_epoch_.load(std::memory_order_acquire));
      if (g_plan.requires_state_upload) ++stats.hip_graph_state_uploads;
      if (g_plan.requires_recapture) ++stats.hip_graph_recaptures;

      // DFlash-2 lossless speculative verification path
      if (req.enable_dflash2 && drafter_ != nullptr) {
        const uint32_t rem = req.max_new_tokens - stats.generated_tokens;
        const uint32_t draft_len = std::min<uint32_t>(
            std::min<uint32_t>(rem, DFlash2Config::kMaxDraftTokens), 4U);
        if (draft_len > 0U) {
          auto& draft_tokens = draft_tokens_scratch;
          auto& draft_probs = draft_probs_scratch;
          draft_tokens.clear();
          draft_probs.clear();
          drafter_->draft_block(next_tok, draft_len, backend_->last_hook_features(),
                                draft_tokens, draft_probs);
          bool draft_valid = (draft_tokens.size() == draft_len && draft_probs.size() == draft_len);
          for (uint32_t k = 0; draft_valid && k < draft_len; ++k) {
            if (draft_tokens[k] < 0 || static_cast<uint32_t>(draft_tokens[k]) >= vocab_size_ ||
                !std::isfinite(draft_probs[k]) || draft_probs[k] < 0.0f || draft_probs[k] > 1.0f) {
              draft_valid = false;
            }
          }
          if (draft_valid) {
            const uint32_t base_pos = pos;
            auto& target_probs_flat = target_probs_flat_scratch;
            target_probs_flat.resize(static_cast<size_t>(draft_len + 1U) * vocab_size_);
            // Verify step 0 (next_tok) + draft_tokens[0..draft_len-1]
            if (!backend_->forward_token(next_tok, pos, logits, lora_stack_, cvec_rt_)) {
              return false;
            }
            ++pos;
            cpu::softmax_f32(logits, std::span<float>(target_probs_flat.data(), vocab_size_));

            for (uint32_t k = 0; k < draft_len; ++k) {
              if (!backend_->forward_token(draft_tokens[k], pos, logits, lora_stack_, cvec_rt_)) {
                return false;
              }
              ++pos;
              cpu::softmax_f32(
                  logits,
                  std::span<float>(target_probs_flat.data() +
                                       static_cast<size_t>(k + 1U) * vocab_size_,
                                   vocab_size_));
            }

            dflash2::DraftBlock draft_blk{};
            draft_blk.anchor_token = static_cast<uint32_t>(std::max<int32_t>(0, next_tok));
            draft_blk.draft_len = std::min<uint32_t>(draft_len, DFlash2Config::kMaxDraftTokens);
            for (uint32_t k = 0; k < draft_blk.draft_len; ++k) {
              const uint32_t dtok = static_cast<uint32_t>(std::max<int32_t>(0, draft_tokens[k]));
              draft_blk.tokens[k] = dtok;
              draft_blk.proposal_dists[k].token_ids[0] = dtok;
              draft_blk.proposal_dists[k].probs[0] = draft_probs[k];
              draft_blk.proposal_dists[k].count = 1U;
            }
            auto& target_spans = target_spans_scratch;
            target_spans.clear();
            target_spans.reserve(static_cast<size_t>(draft_blk.draft_len) + 1U);
            for (uint32_t k = 0; k <= draft_blk.draft_len; ++k) {
              target_spans.emplace_back(
                  target_probs_flat.data() + static_cast<size_t>(k) * vocab_size_, vocab_size_);
            }
            dflash2::DraftSamplingParams sp{};
            sp.temperature = req.sampling.temperature;
            sp.top_p = req.sampling.top_p;
            std::mt19937_64 mt_rng(rng);
            const auto vr = dflash2::verify_block_lossless(
                base_pos, draft_blk,
                std::span<const std::span<const float>>(target_spans), sp, mt_rng);
            rng = mt_rng();

            ++stats.dflash2_steps;
            stats.dflash2_drafted += draft_len;
            stats.dflash2_accepted += vr.accepted_count;

            // Rollback KV cache to base_pos + 1 (for next_tok) + vr.accepted_count
            const uint32_t keep_kv = base_pos + 1U + vr.accepted_count;
            backend_->rollback_kv_to(keep_kv);
            pos = keep_kv;

            // Emit accepted draft tokens
            bool stopped = false;
            for (uint32_t k = 0; k < vr.accepted_count && stats.generated_tokens < req.max_new_tokens;
                 ++k) {
              const int32_t atok = draft_tokens[k];
              if (atok == GlimmerConfig::kEomTokenId) stats.saw_eom_without_stop = true;
              if (req.stop_on_eos_eot && is_stop_token(atok)) {
                stats.stopped_by_eos = (atok == GlimmerConfig::kEosTokenId);
                stats.stopped_by_eot = (atok == GlimmerConfig::kEotTokenId);
                stopped = true;
                break;
              }
              out_tokens.push_back(atok);
              const uint32_t eidx = stats.generated_tokens;
              ++stats.generated_tokens;
              if (on_token && !on_token(atok, eidx)) {
                stopped = true;
                break;
              }
            }
            if (stopped) break;
            next_tok = vr.bonus_token;
            continue;
          }
        }
      }

      // Standard AR step
      if (!backend_->forward_token(next_tok, pos, logits, lora_stack_, cvec_rt_)) return false;
      ++pos;
      next_tok = sample_from_logits(logits);
    }

    return true;
  }

  [[nodiscard]] const graph::GlimmerHipGraphPlanner& graph_planner() const noexcept {
    return graph_planner_;
  }

 private:
  std::shared_ptr<IGlimmerBackend> backend_;
  uint32_t vocab_size_ = 0U;
  const lora::LoraAdapterStack* lora_stack_ = nullptr;
  const cvec::ControlVectorRuntime* cvec_rt_ = nullptr;
  std::shared_ptr<IDFlash2Drafter> drafter_;
  std::atomic<uint64_t> adapter_epoch_{1ULL};
  graph::GlimmerHipGraphPlanner graph_planner_;
  std::mutex gen_mu_;
};

}  // namespace strata::glimmer::runtime
