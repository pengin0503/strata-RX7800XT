#pragma once

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#if __has_include("strata/common/checked_io.hpp")
#include "strata/common/checked_io.hpp"
#else
#include "../../include/strata/common/checked_io.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strata::nemochonk {

// Upstream ggml-org/llama.cpp#35028 DSA Lightning Indexer (`build_indexer_mask`)
// + OCP FP8 E4M3FN KV/Indexer cache accounting (8 DSA layers, 5 KiB/tok).

inline constexpr float fp8_e4m3_to_f32(uint8_t bits) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(bits) & 0x80U) << 24;
  const uint32_t exp = (static_cast<uint32_t>(bits) >> 3) & 0x0FU;
  const uint32_t mant = static_cast<uint32_t>(bits) & 0x07U;
  if (exp == 0U) {
    if (mant == 0U) return std::bit_cast<float>(sign);
    const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
    return std::bit_cast<float>(sign | std::bit_cast<uint32_t>(mag));
  }
  if (exp == 15U && mant == 7U) return std::bit_cast<float>(sign | 0x7FC00000U);
  return std::bit_cast<float>(sign | ((exp + 120U) << 23) | (mant << 20));
}

inline uint8_t f32_to_fp8_e4m3(float x) noexcept {
  const uint32_t u = std::bit_cast<uint32_t>(x);
  const uint8_t sign = static_cast<uint8_t>((u >> 24) & 0x80U);
  const uint32_t abs_u = u & 0x7FFFFFFFU;
  if (abs_u > 0x7F800000U) return static_cast<uint8_t>(sign | 0x7FU); // NaN
  if (abs_u >= 0x43E00000U) return static_cast<uint8_t>(sign | 0x7EU); // saturate +/-448.0f
  if (abs_u < 0x3C800000U) {
    const float scaled = std::bit_cast<float>(abs_u) * 512.0f;
    const float floor_v = std::floor(scaled);
    const float frac = scaled - floor_v;
    uint32_t m_int = static_cast<uint32_t>(floor_v);
    if (frac > 0.5f || (frac == 0.5f && (m_int & 1U) != 0U)) ++m_int;
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(m_int >= 8U ? 0x08U : m_int));
  }
  uint32_t e4 = ((abs_u >> 23) & 0xFFU) - 120U;
  const uint32_t f32_mant = abs_u & 0x7FFFFFU;
  uint32_t m3 = f32_mant >> 20;
  const uint32_t rem = f32_mant & 0xFFFFFU;
  if (rem > 0x80000U || (rem == 0x80000U && (m3 & 1U) != 0U)) {
    if (++m3 == 8U) { m3 = 0U; ++e4; }
  }
  if (e4 > 15U || (e4 == 15U && m3 >= 7U)) { e4 = 15U; m3 = 6U; }
  return static_cast<uint8_t>(sign | static_cast<uint8_t>((e4 << 3) | m3));
}

inline void quantize_f32_to_fp8_e4m3(const float* src, uint8_t* dst, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) dst[i] = f32_to_fp8_e4m3(src[i]);
}

inline constexpr auto kFp8E4m3Decode = [] {
  std::array<float,256> table{};
  for (size_t i=0;i<table.size();++i) table[i]=fp8_e4m3_to_f32(static_cast<uint8_t>(i));
  return table;
}();
inline void dequantize_fp8_e4m3_to_f32(const uint8_t* src, float* dst, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) dst[i] = kFp8E4m3Decode[src[i]];
}

inline void layer_norm_f32(const float* x, const float* weight, const float* bias,
                           float* out, uint32_t dim, float eps) noexcept {
  if (dim == 0U || !x || !out) return;
  const double safe_eps = (std::isfinite(eps) && eps > 0.0f) ? static_cast<double>(eps) : 1e-5;
  double sum = 0.0;
  for (uint32_t i = 0U; i < dim; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    sum += v;
  }
  const double mean = sum / static_cast<double>(dim);

  double var_sum = 0.0;
  for (uint32_t i = 0U; i < dim; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    const double diff = v - mean;
    var_sum += diff * diff;
  }
  const double denom = var_sum / static_cast<double>(dim) + safe_eps;
  const double inv_std = (std::isfinite(denom) && denom > 0.0) ? (1.0 / std::sqrt(denom)) : 0.0;

  for (uint32_t i = 0U; i < dim; ++i) {
    const double v = std::isfinite(x[i]) ? static_cast<double>(x[i]) : 0.0;
    const double norm = (v - mean) * inv_std;
    const double w = (weight && std::isfinite(weight[i])) ? static_cast<double>(weight[i]) : 1.0;
    const double b = (bias && std::isfinite(bias[i])) ? static_cast<double>(bias[i]) : 0.0;
    const double y = norm * w + b;
    out[i] = std::isfinite(y) ? static_cast<float>(y) : 0.0f;
  }
}

inline void linear_project_f32(const float* x, const float* weight, const float* bias,
                               float* out, uint32_t in_dim, uint32_t out_dim) noexcept {
  for (uint32_t o = 0U; o < out_dim; ++o) {
    const float* row = weight + static_cast<size_t>(o) * static_cast<size_t>(in_dim);
    double acc = bias ? static_cast<double>(bias[o]) : 0.0;
    for (uint32_t i = 0U; i < in_dim; ++i) acc += static_cast<double>(row[i]) * static_cast<double>(x[i]);
    out[o] = static_cast<float>(acc);
  }
}

struct DsaLightningIndexerConfig {
  uint32_t n_dsa_layers = kNumDsaLayers;     // 8
  uint32_t hidden_dim = kDim;                // 3072
  uint32_t n_heads = kDsaNumHeads;           // 16
  uint32_t n_kv_heads = kDsaNumKvHeads;      // 1
  uint32_t head_dim = kDsaHeadDim;           // 256
  uint32_t indexer_heads = kDsaIndexerHeads; // 4
  uint32_t indexer_dim = kDsaIndexerHeadDim; // 128
  uint32_t topk = kDsaTopK;                  // 2048
  float norm_eps = 1e-5f;

  bool validate() const noexcept {
    return n_dsa_layers > 0U && hidden_dim > 0U && n_heads > 0U && n_kv_heads > 0U &&
           head_dim > 0U && indexer_heads > 0U && indexer_dim > 0U && topk > 0U &&
           std::isfinite(norm_eps) && norm_eps > 0.0f;
  }

  float weight_scale() const noexcept {
    return static_cast<float>(
        1.0 / std::sqrt(static_cast<double>(indexer_dim) * static_cast<double>(indexer_heads)));
  }
};

struct DsaIndexerLayerWeights {
  const float* indexer_attn_k = nullptr;        // [indexer_dim, hidden_dim]
  const float* indexer_attn_k_bias = nullptr;   // optional [indexer_dim]
  const float* k_norm_w = nullptr;              // optional [indexer_dim]
  const float* k_norm_b = nullptr;              // optional [indexer_dim]
  const float* q_norm_w = nullptr;              // optional [hidden_dim]
  const float* q_norm_b = nullptr;              // optional [hidden_dim]
  const float* indexer_attn_q_b = nullptr;      // [indexer_heads * indexer_dim, hidden_dim]
  const float* indexer_attn_q_b_bias = nullptr; // optional [indexer_heads * indexer_dim]
  const float* indexer_proj = nullptr;          // [indexer_heads, hidden_dim]
  const float* indexer_proj_bias = nullptr;     // optional [indexer_heads]
};

struct DsaFp8MemoryStats {
  uint64_t kv_bytes_per_layer_per_token = 0;        // K(256B) + V(256B) = 512 B
  uint64_t indexer_k_bytes_per_layer_per_token = 0; // Indexer K(128B)   = 128 B
  uint64_t total_bytes_per_layer_per_token = 0;     // 640 B
  uint64_t total_bytes_per_token = 0;               // 8 * 640 B = 5,120 B (5 KiB)
  uint64_t total_kv_bytes = 0;
  uint64_t total_indexer_k_bytes = 0;
  uint64_t total_cache_bytes = 0;
  uint64_t n_tokens = 0;
  bool overflow = false;
};

inline uint64_t dsa_checked_mul_u64(uint64_t a, uint64_t b, bool& overflow) noexcept {
  uint64_t out = 0ULL;
  if (!strata::common::checked_mul_u64(a, b, out)) {
    overflow = true;
    return std::numeric_limits<uint64_t>::max();
  }
  return out;
}

inline DsaFp8MemoryStats compute_dsa_fp8_memory_stats(const DsaLightningIndexerConfig& cfg,
                                                      uint64_t n_tokens) noexcept {
  DsaFp8MemoryStats s{};
  s.n_tokens = n_tokens;
  if (!cfg.validate()) { s.overflow = true; return s; }

  const uint64_t k_bytes = dsa_checked_mul_u64(
      static_cast<uint64_t>(cfg.n_kv_heads), static_cast<uint64_t>(cfg.head_dim), s.overflow);
  s.kv_bytes_per_layer_per_token = dsa_checked_mul_u64(2ULL, k_bytes, s.overflow);
  s.indexer_k_bytes_per_layer_per_token = static_cast<uint64_t>(cfg.indexer_dim);
  if (s.kv_bytes_per_layer_per_token >
      std::numeric_limits<uint64_t>::max() - s.indexer_k_bytes_per_layer_per_token) {
    s.overflow = true;
    return s;
  }
  s.total_bytes_per_layer_per_token =
      s.kv_bytes_per_layer_per_token + s.indexer_k_bytes_per_layer_per_token;

  const uint64_t layers = static_cast<uint64_t>(cfg.n_dsa_layers);
  s.total_bytes_per_token = dsa_checked_mul_u64(layers, s.total_bytes_per_layer_per_token, s.overflow);
  s.total_kv_bytes = dsa_checked_mul_u64(
      n_tokens, dsa_checked_mul_u64(layers, s.kv_bytes_per_layer_per_token, s.overflow), s.overflow);
  s.total_indexer_k_bytes = dsa_checked_mul_u64(
      n_tokens, dsa_checked_mul_u64(layers, s.indexer_k_bytes_per_layer_per_token, s.overflow),
      s.overflow);
  s.total_cache_bytes = dsa_checked_mul_u64(n_tokens, s.total_bytes_per_token, s.overflow);
  return s;
}

class DsaIndexerKeyCache {
 public:
  explicit DsaIndexerKeyCache(const DsaLightningIndexerConfig& cfg = {})
      : cfg_(cfg), layers_(cfg.n_dsa_layers) {}

  const DsaLightningIndexerConfig& config() const noexcept { return cfg_; }

  void reserve(uint32_t max_tokens) {
    if(cfg_.indexer_dim && max_tokens>std::numeric_limits<size_t>::max()/cfg_.indexer_dim) throw std::length_error("indexer reserve overflow");
    const size_t bytes = static_cast<size_t>(max_tokens) * static_cast<size_t>(cfg_.indexer_dim);
    for (auto& buf : layers_) buf.reserve(bytes);
  }

  void clear() noexcept {
    for (auto& buf : layers_) buf.clear();
  }

  bool truncate(uint32_t new_seq_len) noexcept {
    for (uint32_t l = 0U; l < cfg_.n_dsa_layers; ++l) {
      if (new_seq_len > seq_len(l)) return false;
    }
    const size_t bytes = static_cast<size_t>(new_seq_len) * static_cast<size_t>(cfg_.indexer_dim);
    for (auto& buf : layers_) buf.resize(bytes);
    return true;
  }

  uint32_t seq_len(uint32_t layer_idx) const noexcept {
    if (layer_idx >= layers_.size() || cfg_.indexer_dim == 0U) return 0U;
    return static_cast<uint32_t>(layers_[layer_idx].size() / static_cast<size_t>(cfg_.indexer_dim));
  }

  bool append_key_f32(uint32_t layer_idx, const float* k_f32) {
    uint8_t* dst = grow_slot(layer_idx, k_f32 != nullptr);
    if (!dst) return false;
    quantize_f32_to_fp8_e4m3(k_f32, dst, static_cast<size_t>(cfg_.indexer_dim));
    return true;
  }

  bool append_key_fp8(uint32_t layer_idx, const uint8_t* k_fp8) {
    if(layer_idx>=layers_.size() || !k_fp8)return false;
    auto& buf=layers_[layer_idx];
    const uintptr_t start=reinterpret_cast<uintptr_t>(buf.data()), src=reinterpret_cast<uintptr_t>(k_fp8);
    const size_t offset=src>=start && src-start<buf.size() ? size_t(src-start) : SIZE_MAX;
    if(offset!=SIZE_MAX && cfg_.indexer_dim>buf.size()-offset)return false;
    uint8_t* dst = grow_slot(layer_idx, true);
    if (!dst) return false;
    std::copy_n(offset==SIZE_MAX ? k_fp8 : buf.data()+offset, static_cast<size_t>(cfg_.indexer_dim), dst);
    return true;
  }

  const uint8_t* key_fp8(uint32_t layer_idx, uint32_t pos) const noexcept {
    if (layer_idx >= layers_.size() || pos >= seq_len(layer_idx)) return nullptr;
    return layers_[layer_idx].data() + static_cast<size_t>(pos) * static_cast<size_t>(cfg_.indexer_dim);
  }

  bool read_key_f32(uint32_t layer_idx, uint32_t pos, float* out_f32) const noexcept {
    const uint8_t* ptr = key_fp8(layer_idx, pos);
    if (!ptr || !out_f32) return false;
    dequantize_fp8_e4m3_to_f32(ptr, out_f32, static_cast<size_t>(cfg_.indexer_dim));
    return true;
  }

  uint64_t indexer_k_bytes_stored() const noexcept {
    uint64_t total = 0ULL;
    for (const auto& buf : layers_) total += static_cast<uint64_t>(buf.size());
    return total;
  }

  DsaFp8MemoryStats memory_stats_for_tokens(uint64_t n_tokens) const noexcept {
    return compute_dsa_fp8_memory_stats(cfg_, n_tokens);
  }

 private:
  friend class DsaLightningIndexer;
  uint8_t* grow_slot(uint32_t layer_idx,bool valid_src) {
    return valid_src?grow_rows(layer_idx,1U):nullptr;
  }
  uint8_t* grow_rows(uint32_t layer_idx,uint32_t n) {
    if(layer_idx>=layers_.size() || !n || !cfg_.indexer_dim)return nullptr;
    auto& buf=layers_[layer_idx];
    const size_t old=buf.size();
    if(size_t(n)>(buf.max_size()-old)/cfg_.indexer_dim ||
       n>std::numeric_limits<uint32_t>::max()-old/cfg_.indexer_dim)return nullptr;
    buf.resize(old+size_t(n)*cfg_.indexer_dim);
    return buf.data()+old;
  }

  DsaLightningIndexerConfig cfg_;
  std::vector<std::vector<uint8_t>> layers_;
};

struct BuildIndexerMaskOptions {
  bool materialize_additive_mask = false;
  bool return_scores = false;
};

struct IndexerMaskResult {
  bool valid = false;
  bool bypass = false; // true when n_kv <= topk (exact dense causal attention)
  uint32_t n_tokens = 0;
  uint32_t n_kv = 0;
  uint32_t topk = 0;
  std::vector<std::vector<uint32_t>> selected_positions;
  std::vector<float> additive_mask;
  std::vector<float> scores;
};

class DsaLightningIndexer {
 public:
  explicit DsaLightningIndexer(const DsaLightningIndexerConfig& cfg = {})
      : cfg_(cfg), cache_(cfg) {}

  const DsaLightningIndexerConfig& config() const noexcept { return cfg_; }
  DsaIndexerKeyCache& cache() noexcept { return cache_; }
  const DsaIndexerKeyCache& cache() const noexcept { return cache_; }

  bool append_keys(uint32_t layer_idx, const float* x, uint32_t n_tokens,
                   const DsaIndexerLayerWeights& w) {
    if (!cfg_.validate() || layer_idx >= cfg_.n_dsa_layers || !x || !w.indexer_attn_k) return false;
    if (n_tokens == 0U) return true;

    k_workspace_.resize(cfg_.indexer_dim);
    auto& k_raw=k_workspace_;
    uint8_t* rows=cache_.grow_rows(layer_idx,n_tokens);
    if(!rows)return false;
    for (uint32_t t = 0U; t < n_tokens; ++t) {
      const float* x_tok = x + static_cast<size_t>(t) * static_cast<size_t>(cfg_.hidden_dim);
      linear_project_f32(x_tok, w.indexer_attn_k, w.indexer_attn_k_bias,
                         k_raw.data(), cfg_.hidden_dim, cfg_.indexer_dim);
      // LayerNorm's complete reductions precede writes, so normalize in place.
      layer_norm_f32(k_raw.data(), w.k_norm_w, w.k_norm_b,
                     k_raw.data(), cfg_.indexer_dim, cfg_.norm_eps);
      quantize_f32_to_fp8_e4m3(k_raw.data(),rows+size_t(t)*cfg_.indexer_dim,cfg_.indexer_dim);
    }
    return true;
  }

  // Upstream ggml-org/llama.cpp#35028 `build_indexer_mask` (bypass when n_kv <= topk).
  IndexerMaskResult build_indexer_mask(uint32_t layer_idx, const float* x, uint32_t n_tokens,
                                       const uint32_t* q_positions, const DsaIndexerLayerWeights& w,
                                       const BuildIndexerMaskOptions& opts = {}) const {
    IndexerMaskResult res{};
    if (!cfg_.validate() || layer_idx >= cfg_.n_dsa_layers || n_tokens == 0U) return res;

    const uint32_t n_kv = cache_.seq_len(layer_idx);
    res.n_tokens = n_tokens;
    res.n_kv = n_kv;
    res.topk = cfg_.topk;
    if (n_kv <= cfg_.topk) { res.valid = true; res.bypass = true; return res; }
    if (!x || !w.indexer_attn_q_b || !w.indexer_proj || (!q_positions && n_tokens>n_kv)) return res;
    const uint8_t* keys=cache_.layers_[layer_idx].data();

    const uint64_t q_out_dim_u64 =
        static_cast<uint64_t>(cfg_.indexer_heads) * static_cast<uint64_t>(cfg_.indexer_dim);
    if (q_out_dim_u64 == 0ULL || q_out_dim_u64 > std::numeric_limits<uint32_t>::max()) return res;
    const uint32_t q_out_dim = static_cast<uint32_t>(q_out_dim_u64);
    const float w_scale = cfg_.weight_scale();
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if((opts.materialize_additive_mask || opts.return_scores) && n_kv && n_tokens>std::numeric_limits<size_t>::max()/n_kv)return res;
    const size_t total_elems = (opts.materialize_additive_mask || opts.return_scores) ? static_cast<size_t>(n_tokens) * static_cast<size_t>(n_kv) : 0U;

    res.selected_positions.resize(static_cast<size_t>(n_tokens));
    if (opts.materialize_additive_mask) res.additive_mask.assign(total_elems, neg_inf);
    if (opts.return_scores) res.scores.assign(total_elems, neg_inf);

    std::vector<float> x_norm(static_cast<size_t>(cfg_.hidden_dim));
    std::vector<float> q_vec(static_cast<size_t>(q_out_dim));
    std::vector<float> head_weights(static_cast<size_t>(cfg_.indexer_heads));
    std::vector<double> k_dequant(static_cast<size_t>(cfg_.indexer_dim));
    std::vector<double> q_double(static_cast<size_t>(q_out_dim));
    DsaScoreFrontier frontier;

    for (uint32_t qi = 0U; qi < n_tokens; ++qi) {
      uint32_t q_pos = 0U;
      if (q_positions != nullptr) {
        q_pos = q_positions[qi];
      } else {
        q_pos = (n_kv - n_tokens) + qi;
      }

      const uint64_t vis_u64 = static_cast<uint64_t>(q_pos) + 1ULL;
      const uint32_t n_visible =
          (vis_u64 < static_cast<uint64_t>(n_kv)) ? static_cast<uint32_t>(vis_u64) : n_kv;
      // The global cache may exceed K while this query's causal window does
      // not. In that case every visible row wins independently of its score.
      // Preserve the diagnostic path when exact scores were requested.
      if (!opts.return_scores && n_visible <= cfg_.topk) {
        auto& ids = res.selected_positions[qi];
        ids.resize(n_visible);
        std::iota(ids.begin(), ids.end(), 0U);
        if (opts.materialize_additive_mask) {
          std::fill_n(res.additive_mask.data() + static_cast<size_t>(qi) * n_kv, n_visible, 0.0f);
        }
        continue;
      }
      const float* x_tok = x + static_cast<size_t>(qi) * static_cast<size_t>(cfg_.hidden_dim);

      layer_norm_f32(x_tok, w.q_norm_w, w.q_norm_b, x_norm.data(), cfg_.hidden_dim, cfg_.norm_eps);
      linear_project_f32(x_norm.data(), w.indexer_attn_q_b, w.indexer_attn_q_b_bias,
                         q_vec.data(), cfg_.hidden_dim, q_out_dim);
      linear_project_f32(x_tok, w.indexer_proj, w.indexer_proj_bias,
                         head_weights.data(), cfg_.hidden_dim, cfg_.indexer_heads);
      for (uint32_t h = 0U; h < cfg_.indexer_heads; ++h) head_weights[h] *= w_scale;
      std::copy(q_vec.begin(), q_vec.end(), q_double.begin());

      const size_t row_off = static_cast<size_t>(qi) * static_cast<size_t>(n_kv);
      float* row_scores=opts.return_scores ? res.scores.data()+row_off : nullptr;
      if(!row_scores)frontier.reset(std::min(n_visible,cfg_.topk));
      for (uint32_t t = 0U; t < n_visible; ++t) {
        const uint8_t* key = keys+size_t(t)*cfg_.indexer_dim;
        for (size_t d=0;d<k_dequant.size();++d) k_dequant[d]=kFp8E4m3Decode[key[d]];
        double total_score = 0.0;
        for (uint32_t h = 0U; h < cfg_.indexer_heads; ++h) {
          const double* q_h = q_double.data() + static_cast<size_t>(h) * static_cast<size_t>(cfg_.indexer_dim);
          double dot = 0.0;
          for (uint32_t d = 0U; d < cfg_.indexer_dim; ++d) {
            dot += q_h[d] * k_dequant[d];
          }
          if (!std::isfinite(dot)) {
            total_score = std::numeric_limits<double>::quiet_NaN();
            break;
          }
          total_score += static_cast<double>(head_weights[h]) * (dot > 0.0 ? dot : 0.0);
        }
        const double max_f32=static_cast<double>(std::numeric_limits<float>::max());
        const float score=std::isfinite(total_score)?static_cast<float>(std::clamp(total_score,-max_f32,max_f32)):neg_inf;
        if(row_scores)row_scores[t]=score;
        else frontier.push(t,score);
      }

      auto& picked=res.selected_positions[qi];
      if(row_scores)select_dsa_topk_positions(std::span<const float>(row_scores,n_visible),cfg_.topk,picked);
      else frontier.finish(picked);
      if (opts.materialize_additive_mask) {
        float* dst_mask = res.additive_mask.data() + row_off;
        for (uint32_t pos : picked) dst_mask[pos] = 0.0f;
      }
    }

    res.valid = true;
    res.bypass = false;
    return res;
  }

  DsaFp8MemoryStats memory_stats(uint64_t n_tokens) const noexcept {
    return compute_dsa_fp8_memory_stats(cfg_, n_tokens);
  }

 private:
  DsaLightningIndexerConfig cfg_;
  DsaIndexerKeyCache cache_;
  std::vector<float> k_workspace_;
};

} // namespace strata::nemochonk
