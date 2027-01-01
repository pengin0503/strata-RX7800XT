#include "nemochonk_backend.hpp"
#include "cpu/nemochonk_packed_gguf_matrix.hpp"
#include "nemochonk_dsa_lightning_indexer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cfenv>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <new>
#include <sstream>

namespace strata::nemochonk {
namespace {

inline constexpr float kSoftplusInfClamp = 104.0f;
inline constexpr float kKeyNormEps = 1.0e-12f;
inline constexpr float kFp8E4M3Max = 448.0f;

using cpu::sanitize_finite_f32;
inline float sanitize_f32(float x) noexcept { return sanitize_finite_f32(x); }

inline float safe_softplus_f32(float x) noexcept {
  if (std::isnan(x)) return 0.0f;
  if (!std::isfinite(x)) return (x > 0.0f) ? kSoftplusInfClamp : 0.0f;
  const float ax = std::fabs(x);
  return std::log1p(std::exp(-ax)) + std::fmax(x, 0.0f);
}

inline float safe_softplus_decay_f32(float raw_decay, float decay_scale) noexcept {
  const float sp = safe_softplus_f32(raw_decay);
  const float sc = std::isfinite(decay_scale) ? std::fmax(decay_scale, 0.0f) : 1.0f;
  const float g = std::fmin(sp * sc, kSoftplusInfClamp);
  return std::exp(-g);
}

inline float safe_silu_f32(float z) noexcept {
  if (std::isnan(z)) return 0.0f;
  if (!std::isfinite(z)) return (z > 0.0f) ? kSoftplusInfClamp : 0.0f;
  if (z >= 0.0f) {
    return z / (1.0f + std::exp(-z));
  }
  const float ez = std::exp(z);
  return z * (ez / (1.0f + ez));
}

template<bool BFinite = false>
inline float dot_f32(const float* a, const float* b, uint32_t k) noexcept {
  double acc = 0.0;
  for (uint32_t i = 0U; i < k; ++i) {
    const float bv=BFinite?b[i]:sanitize_f32(b[i]);
    acc += static_cast<double>(sanitize_f32(a[i])) * static_cast<double>(bv);
  }
  if (!std::isfinite(acc)) return 0.0f;
  const float out = static_cast<float>(acc);
  return std::isfinite(out) ? out : 0.0f;
}

template<bool Finite>
inline std::pair<float,float> paired_dot_f32(const float* a,const float* b,const float* x,uint32_t n) noexcept {
  double da=0.0,db=0.0;
  for(uint32_t i=0;i<n;++i) {
    const double v=static_cast<double>(Finite?x[i]:sanitize_f32(x[i]));
    da+=static_cast<double>(sanitize_f32(a[i]))*v;
    db+=static_cast<double>(sanitize_f32(b[i]))*v;
  }
  const auto finish=[](double v){return std::isfinite(v)?sanitize_f32(static_cast<float>(v)):0.0f;};
  return {finish(da),finish(db)};
}

inline float dot_finite_f32(const float* a,const float* b,uint32_t n) noexcept {
  double acc=0.0;
  for(uint32_t i=0;i<n;++i) acc+=static_cast<double>(a[i])*static_cast<double>(b[i]);
  if(!std::isfinite(acc))return 0.0f;
  return sanitize_f32(static_cast<float>(acc));
}

inline void gemv_f32(const float* w,
                     const float* x,
                     float* y,
                     uint32_t rows,
                     uint32_t cols,
                     const float* bias = nullptr) noexcept {
  // The same activation is consumed by every row. Check it once,
  // not rows*cols times. Weight guards and the FP64 addition order remain.
  const bool finite=std::all_of(x,x+cols,[](float v){return std::isfinite(v);});
  if (finite) {
    for (uint32_t r=0;r<rows;++r) {
      const float b=bias ? sanitize_f32(bias[r]) : 0.0f;
      y[r]=sanitize_f32(dot_f32<true>(w+size_t(r)*cols,x,cols)+b);
    }
  } else {
    for (uint32_t r=0;r<rows;++r) {
      const float b=bias ? sanitize_f32(bias[r]) : 0.0f;
      y[r]=sanitize_f32(dot_f32(w+size_t(r)*cols,x,cols)+b);
    }
  }
}

// One resolved projection for either an explicitly supplied FP32 matrix
// or a resident physical GGUF matrix. Validate all mandatory geometry before
// a recurrence or KV publication; missing packed members alone may use the
// supplied FP32 path. A declared incompatible view never silently falls back.
struct CpuProjection {
  const float* fp32=nullptr;
  const cpu::PackedGgufCpuMatrixView* packed=nullptr;
  uint32_t rows=0,cols=0;

  bool present() const noexcept { return packed||fp32; }
  bool valid() const noexcept {
    return rows&&cols&&(packed ? (packed->valid() && packed->rows()==rows && packed->cols()==cols) : fp32!=nullptr);
  }
  bool project(const float* x,float* y,std::vector<float>& scratch) const {
    if(packed)return packed->gemv(std::span<const float>(x,cols),std::span<float>(y,rows),scratch);
    gemv_f32(fp32,x,y,rows,cols);
    return true;
  }
  bool project_batch(std::span<const float> xs,std::span<float> ys,
                     std::vector<float>& scratch) const {
    if(!valid()||xs.empty()||xs.size()%cols||xs.size()/cols>SIZE_MAX/rows||
       ys.size()!=xs.size()/cols*rows)return false;
    if(packed)return packed->gemv_batch(xs,ys,scratch);
    const size_t n=xs.size()/cols;
    const bool finite=std::all_of(xs.begin(),xs.end(),[](float v){return std::isfinite(v);});
    // A row element is shared by the four independent FP64 accumulators.
    // The addition order within each token stays identical to dot_f32.
    auto run=[&]<bool Finite>() {
      for(uint32_t r=0;r<rows;++r) {
        const float* w=fp32+size_t(r)*cols;
        size_t t=0;
        for(;n-t>=4;t+=4) {
          std::array<double,4> sums{};
          const float* x=xs.data()+t*cols;
          for(size_t i=0;i<cols;++i) {
            const double a=sanitize_f32(w[i]);
            for(size_t j=0;j<4;++j)
              sums[j]+=a*double(Finite?x[j*cols+i]:sanitize_f32(x[j*cols+i]));
          }
          for(size_t j=0;j<4;++j)
            ys[(t+j)*rows+r]=sanitize_f32(sanitize_f32(static_cast<float>(sums[j]))+0.0f);
        }
        for(;t<n;++t)
          ys[t*rows+r]=sanitize_f32(dot_f32<Finite>(w,xs.data()+t*cols,cols)+0.0f);
      }
    };
    if(finite)run.template operator()<true>();else run.template operator()<false>();
    return true;
  }
};

template<class Packed>
CpuProjection resolve_projection(const float* fp32,const Packed* packed,
                                cpu::OptionalPackedProjection Packed::*member,
                                uint32_t rows,uint32_t cols) {
  const auto* v=packed&&((packed->*member).has_value()) ? &((packed->*member).value()) : nullptr;
  return {fp32,v,rows,cols};
}

bool prepare_projection_scratch(std::vector<float>& scratch,std::initializer_list<CpuProjection> projections) {
  size_t n=scratch.size();
  for(const auto& p:projections)if(p.packed)n=std::max<size_t>(n,p.cols);
  try { if(n>scratch.size())scratch.resize(n); }
  catch(const std::bad_alloc&) { return false; }
  catch(const std::length_error&) { return false; }
  return true;
}

// OCP FP8 E4M3FN (bias=7, max=448.0, NaN=0x7F/0xFF) -> FP32 with finite guard.
inline float fp8_e4m3fn_to_f32(uint8_t bits) noexcept {
  // Reuse the canonical wire LUT. The CPU reference historically guards
  // NaN codes to positive zero, unlike the raw codec which preserves NaN.
  return (bits & 0x7fU) == 0x7fU ? 0.0f : kFp8E4m3Decode[bits];
}

// FP32 -> OCP FP8 E4M3FN (round-to-nearest, clamped to [-448, +448], NaN/Inf -> 0).
inline uint8_t f32_to_fp8_e4m3fn(float x) noexcept {
  if (!std::isfinite(x)) return 0U;
  const uint32_t raw_bits = std::bit_cast<uint32_t>(x);
  const uint32_t sign = (raw_bits >> 31U) & 1U;
  float ax = std::fabs(x);
  if (ax == 0.0f) return static_cast<uint8_t>(sign << 7U);
  if (ax > kFp8E4M3Max) ax = kFp8E4M3Max;

  // Smallest normal in E4M3FN is 2^(1 - 7) = 2^-6 = 1/64.
  if (ax < (1.0f / 64.0f)) {
    const long rounded = std::lrintf(ax * 512.0f);
    const uint32_t m = (rounded <= 0L) ? 0U : static_cast<uint32_t>(rounded);
    if (m >= 8U) {
      return static_cast<uint8_t>((sign << 7U) | (1U << 3U));
    }
    return static_cast<uint8_t>((sign << 7U) | (m & 7U));
  }

  int e2 = 0;
  const float frac = std::frexp(ax, &e2); // ax = frac * 2^e2, frac in [0.5, 1.0)
  int biased = (e2 - 1) + 7;
  const long rounded = std::lrintf((frac * 2.0f - 1.0f) * 8.0f);
  uint32_t m = (rounded <= 0L) ? 0U : static_cast<uint32_t>(rounded);
  if (m >= 8U) {
    m = 0U;
    ++biased;
  }
  if (biased >= 15) {
    biased = 15;
    if (m > 6U) m = 6U; // Avoid 0x7F/0xFF NaN encoding
  }
  if (biased < 1) {
    biased = 1;
    m = 0U;
  }
  return static_cast<uint8_t>((sign << 7U) | (static_cast<uint32_t>(biased) << 3U) | (m & 7U));
}

inline void quantize_finite_vec_fp8_e4m3fn(const float* src,
                                    uint32_t n,
                                    uint8_t* dst_fp8,
                                    float* scale_out) noexcept {
  float max_abs = 0.0f;
  for (uint32_t i = 0U; i < n; ++i) {
    const float v = std::fabs(src[i]);
    if (v > max_abs) max_abs = v;
  }
  const float scale = (max_abs > 0.0f) ? (max_abs / kFp8E4M3Max) : 1.0f;
  if(max_abs>0.f && max_abs<=kFp8E4M3Max/std::numeric_limits<float>::max()) {
    // The reciprocal cannot be represented in float, even for valid finite
    // KV. Normalize against the scale actually stored, including subnormals.
    const float stored=std::max(scale,std::numeric_limits<float>::denorm_min());
    const bool nearest=std::fegetround()==FE_TONEAREST;
    *scale_out=stored;
    for(uint32_t i=0;i<n;++i) {
      const float v=static_cast<float>(double(src[i])/double(stored));
      dst_fp8[i]=nearest?f32_to_fp8_e4m3(v):f32_to_fp8_e4m3fn(v);
    }
    return;
  }
  const float inv_scale = (max_abs > 0.0f) ? (kFp8E4M3Max / max_abs) : 0.0f;
  *scale_out = scale;
  // Normal nearest-even mode uses the canonical bit encoder. Preserve
  // legacy lrintf semantics for an explicitly changed host rounding mode.
  const bool nearest=std::fegetround()==FE_TONEAREST;
  for (uint32_t i = 0U; i < n; ++i) {
    const float v=src[i]*inv_scale;
    dst_fp8[i]=nearest ? (std::isfinite(v)?f32_to_fp8_e4m3(v):uint8_t{0}) : f32_to_fp8_e4m3fn(v);
  }
}

} // namespace

// ============================================================================
// CpuNemoChonkBackend Implementation
// ============================================================================

const char* CpuNemoChonkBackend::backend_name() const noexcept {
  return "cpu_reference_zen5";
}

std::string CpuNemoChonkBackend::device_info() const {
  std::ostringstream oss;
  oss << "CPU Reference / Zen-5 Backend (ISA=" << cpu::active_simd_isa_name()
      << ", dim=" << dims_.dim
      << ", sublayers=" << dims_.num_sublayers
      << ", max_ctx=" << max_ctx_ << ")";
  return oss.str();
}

NemoChonkBackendStats CpuNemoChonkBackend::stats() const {
  NemoChonkBackendStats st{};
  st.current_seq_len = seq_len_;
  st.max_context_tokens = max_ctx_;
  st.active_simd_isa = cpu::active_simd_isa_name();

  for (const auto& g : gdp_states_) {
    st.gdp_state_bytes += static_cast<uint64_t>(g.conv_state.size()) * sizeof(float);
    st.gdp_state_bytes += static_cast<uint64_t>(g.recurrent_state.size()) * sizeof(float);
  }
  for (const auto& d : dsa_kv_) {
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.k_fp8.capacity());
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.v_fp8.capacity());
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.idx_k_fp8.capacity());
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.k_scales.capacity()) * sizeof(float);
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.v_scales.capacity()) * sizeof(float);
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.idx_k_scales.capacity()) * sizeof(float);
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.k_f32.capacity()) * sizeof(float);
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.v_f32.capacity()) * sizeof(float);
    st.dsa_kv_allocated_bytes += static_cast<uint64_t>(d.idx_k_f32.capacity()) * sizeof(float);
  }
  for(const auto& g:append_saved_gdp_)
    st.append_checkpoint_bytes+=uint64_t(g.conv_state.capacity()+g.recurrent_state.capacity())*sizeof(float);
  st.append_checkpoint_bytes+=append_saved_mask_.capacity();
  st.append_checkpoint_bytes+=uint64_t(append_saved_lengths_.capacity())*sizeof(uint32_t);
  st.packed_parallel_dispatches=packed_parallel_dispatches_;
  st.packed_parallel_fallbacks=packed_parallel_fallbacks_;
  st.moe_ram_hits=packed_cpu_expert_reads_;
  for (const auto& tc : moe_tier_caches_) {
    st.moe_vram_hits += tc.vram_hits();
    st.moe_ram_hits += tc.ram_hits();
  }
  return st;
}

bool CpuNemoChonkBackend::init(const NemoChonkModelDims& dims,
                               const NemoChonkBackendOpts& opts,
                               std::string* err) {
  if (!dims.validate(err)) {
    initialized_ = false;
    return false;
  }
  if (opts.max_context_tokens == 0U) {
    if (err) *err = "opts.max_context_tokens must be > 0";
    initialized_ = false;
    return false;
  }

  // A failed reconfiguration must never leave a partially rebuilt backend
  // advertising itself as initialized. Report actual allocation failure.
  initialized_=false;
  try {
  dims_ = dims;
  opts_ = opts;
  max_ctx_ = std::min<uint32_t>(opts.max_context_tokens, dims.max_position_embeddings);
  seq_len_ = 0U;
  state_epoch_ = 0ULL;
  packed_cpu_expert_reads_=0;
  append_checkpoint_active_=false;
  // Model reconfiguration may have different shapes. Release the previous
  // checkpoint/worker capacities instead of retaining an unrelated model.
  decltype(append_saved_gdp_){}.swap(append_saved_gdp_);
  decltype(append_saved_mask_){}.swap(append_saved_mask_);
  decltype(append_saved_lengths_){}.swap(append_saved_lengths_);
  packed_expert_pool_.reset();
  decltype(packed_worker_scratch_){}.swap(packed_worker_scratch_);
  decltype(packed_pick_outputs_){}.swap(packed_pick_outputs_);
  packed_parallel_dispatches_=packed_parallel_fallbacks_=0;

  // Allocate GDP recurrent + conv4 states
  gdp_states_.clear();
  gdp_states_.resize(dims_.num_gdp_layers);
  const size_t conv_elems =
      static_cast<size_t>(dims_.dim) * static_cast<size_t>(dims_.gdp_conv_kernel);
  const size_t rec_elems =
      static_cast<size_t>(dims_.gdp_num_v_heads) * static_cast<size_t>(dims_.gdp_v_dim) *
      static_cast<size_t>(dims_.gdp_qk_dim);
  for (auto& g : gdp_states_) {
    g.conv_state.assign(conv_elems, 0.0f);
    g.recurrent_state.assign(rec_elems, 0.0f);
  }

  // Allocate DSA storage on first use, independently per layer and dtype.
  // A large context capacity is not a request to fault every future page.
  dsa_kv_.clear();
  dsa_kv_.resize(dims_.num_dsa_layers);

  // Allocate per-MoE-layer 0-SSD Hot-VRAM / Cold-RAM tier trackers
  moe_tier_caches_.clear();
  moe_tier_caches_.reserve(dims_.num_moe_layers);
  for (uint32_t l = 0U; l < dims_.num_moe_layers; ++l) {
    moe_tier_caches_.emplace_back(opts_.vram_hot_experts_per_layer, opts_.decaying_expert_heat);
  }

  // Pre-size reusable scratch buffers
  scratch_conv_out_.resize(dims_.dim);
  scratch_q_.resize(static_cast<size_t>(dims_.gdp_num_qk_heads) * dims_.gdp_qk_dim);
  scratch_k_h3_.resize(static_cast<size_t>(dims_.gdp_num_qk_heads) *
                       dims_.gdp_householder_order * dims_.gdp_qk_dim);
  scratch_v_h3_.resize(static_cast<size_t>(dims_.gdp_num_v_heads) *
                       dims_.gdp_householder_order * dims_.gdp_v_dim);
  scratch_beta_h3_.resize(static_cast<size_t>(dims_.gdp_num_v_heads) *
                          dims_.gdp_householder_order);
  scratch_decay_.resize(dims_.gdp_num_v_heads);
  scratch_z_gate_.resize(static_cast<size_t>(dims_.gdp_num_v_heads) * dims_.gdp_v_dim);
  scratch_gdp_heads_.resize(static_cast<size_t>(dims_.gdp_num_v_heads) * dims_.gdp_v_dim);

  scratch_dsa_q_.resize(static_cast<size_t>(dims_.dsa_num_heads) * dims_.dsa_head_dim);
  scratch_dsa_k_.resize(dims_.dsa_head_dim);
  scratch_dsa_v_.resize(dims_.dsa_head_dim);
  scratch_dsa_idx_q_.resize(static_cast<size_t>(dims_.dsa_indexer_heads) *
                            dims_.dsa_indexer_head_dim);
  scratch_dsa_idx_k_.resize(dims_.dsa_indexer_head_dim);
  scratch_dsa_index_weights_.resize(dims_.dsa_indexer_heads);
  scratch_dsa_attn_.resize(static_cast<size_t>(dims_.dsa_num_heads) * dims_.dsa_head_dim);

  scratch_moe_logits_.resize(dims_.moe_num_routed_experts);
  scratch_moe_latent_in_.resize(dims_.moe_expert_latent_dim);
  scratch_moe_latent_accum_.resize(dims_.moe_expert_latent_dim);
  scratch_moe_expert_out_.resize(dims_.moe_expert_latent_dim);
  scratch_moe_hidden_.resize(dims_.moe_expert_hidden_dim);
  scratch_moe_shared_hidden_.resize(dims_.moe_expert_hidden_dim);
  scratch_moe_routed_out_.resize(dims_.dim);

  scratch_dense_hidden_.resize(dims_.hidden_dim);
  scratch_wide_inputs_.resize(dims_.wide_residuals);
  scratch_wide_inject_.resize(dims_.wide_residuals);
  scratch_wide_coeffs_.clear();
  scratch_gdp_k_hat_.resize(size_t(dims_.gdp_qk_dim)*dims_.gdp_householder_order);
  scratch_gdp_beta_.resize(dims_.gdp_householder_order);
  scratch_gdp_live_.reserve(dims_.gdp_householder_order);
  scratch_gdp_o_vec_.resize(dims_.gdp_v_dim);
  scratch_dsa_idx_k_deq_.resize(dims_.dsa_indexer_head_dim);
  scratch_dsa_k_deq_.resize(dims_.dsa_head_dim);
  scratch_dsa_v_deq_.resize(dims_.dsa_head_dim);
  scratch_dsa_max_logits_.resize(dims_.dsa_num_heads);
  scratch_dsa_inv_sum_.resize(dims_.dsa_num_heads);
  scratch_dsa_active_index_heads_.reserve(dims_.dsa_indexer_heads);
  scratch_dsa_selected_.reserve(std::min<uint32_t>(max_ctx_, dims_.dsa_top_k));
  scratch_dsa_attn_logits_.clear();
  rope_cache_valid_=false;
  rope_tile_count_=0;

  initialized_ = true;
  return true;
  }catch(const std::bad_alloc&) {
    if(err)*err="CPU backend resident state allocation failed";
    return false;
  }catch(const std::length_error&) {
    if(err)*err="CPU backend state extent exceeds host capacity";
    return false;
  }
}

bool CpuNemoChonkBackend::ensure_dsa_rows(DsaLayerKvCache& cache, uint32_t needed) {
  if (needed <= cache.allocated_rows) return true;
  if (needed > max_ctx_) return false;
  const uint64_t page=dims_.dsa_page_size_tokens;
  const uint64_t rounded=(uint64_t(needed)+page-1)/page*page;
  // Geometric growth amortizes page faults and reallocation but does not
  // reserve the entire declared context at the outset.
  const uint64_t doubled=uint64_t(cache.allocated_rows)*2U;
  const uint32_t rows=static_cast<uint32_t>(std::min<uint64_t>(max_ctx_,std::max(rounded,doubled)));
  if (rows > std::numeric_limits<size_t>::max()/dims_.dsa_head_dim ||
      rows > std::numeric_limits<size_t>::max()/dims_.dsa_indexer_head_dim) return false;
  const size_t kv=size_t(rows)*dims_.dsa_head_dim, idx=size_t(rows)*dims_.dsa_indexer_head_dim;
  try {
    if (opts_.fp8_dsa_kv) {
      cache.k_fp8.resize(kv); cache.v_fp8.resize(kv); cache.idx_k_fp8.resize(idx);
      cache.k_scales.resize(rows,1.0f); cache.v_scales.resize(rows,1.0f); cache.idx_k_scales.resize(rows,1.0f);
    } else {
      cache.k_f32.resize(kv); cache.v_f32.resize(kv); cache.idx_k_f32.resize(idx);
    }
  } catch (const std::bad_alloc&) { return false; }
    catch (const std::length_error&) { return false; }
  cache.allocated_rows=rows;
  return true;
}

const NemoChonkModelDims& CpuNemoChonkBackend::dims() const noexcept {
  return dims_;
}

void CpuNemoChonkBackend::reset_state() {
  append_checkpoint_active_=false;
  seq_len_ = 0U;
  state_epoch_ = 0ULL;
  for (auto& g : gdp_states_) {
    std::fill(g.conv_state.begin(), g.conv_state.end(), 0.0f);
    std::fill(g.recurrent_state.begin(), g.recurrent_state.end(), 0.0f);
  }
  // Inactive DSA rows are private allocation capacity, not model state.
  // Every new row is fully published by dsa_sparse_mqa_step before length
  // advances; snapshots and attention can only read below logical length.
  for(auto& d:dsa_kv_) {
    d.seq_len=0U;
    d.k_f32_finite=d.v_f32_finite=d.idx_f32_finite=true;
  }
}

uint32_t CpuNemoChonkBackend::current_seq_len() const noexcept {
  return seq_len_;
}

cpu::ExpertDequantDotRegistry& CpuNemoChonkBackend::expert_dot_registry() noexcept {
  return dot_registry_;
}

const cpu::ExpertDequantDotRegistry& CpuNemoChonkBackend::expert_dot_registry() const noexcept {
  return dot_registry_;
}

QuantCodecRegistry& CpuNemoChonkBackend::quant_codec_registry() noexcept {
  return quant_registry_;
}

const QuantCodecRegistry& CpuNemoChonkBackend::quant_codec_registry() const noexcept {
  return quant_registry_;
}

const ZeroSsdExpertTierCache* CpuNemoChonkBackend::moe_tier_cache(
    uint32_t moe_layer_idx) const noexcept {
  if (moe_layer_idx >= moe_tier_caches_.size()) return nullptr;
  return &moe_tier_caches_[moe_layer_idx];
}

bool CpuNemoChonkBackend::rmsnorm(const float* x,
                                  const float* weight,
                                  float* out,
                                  uint32_t n,
                                  float eps) {
  if (!x || !out || n == 0U) return false;
  const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : 1.0e-6f;
  double sum_sq = 0.0;
  bool input_finite=true;
  for (uint32_t i = 0U; i < n; ++i) {
    const float raw=x[i];
    const bool finite=std::isfinite(raw);
    input_finite&=finite;
    const float v=finite?raw:0.0f;
    sum_sq += static_cast<double>(v) * static_cast<double>(v);
  }
  const double mean_sq = sum_sq / static_cast<double>(n);
  const float inv_rms = static_cast<float>(1.0 / std::sqrt(mean_sq + static_cast<double>(safe_eps)));
  if(input_finite) {
    for(uint32_t i=0;i<n;++i) {
      const float w=weight?sanitize_f32(weight[i]):1.0f;
      out[i]=sanitize_f32(x[i]*inv_rms*w);
    }
  }else{
    for(uint32_t i=0;i<n;++i) {
      const float w=weight?sanitize_f32(weight[i]):1.0f;
      out[i]=sanitize_f32(sanitize_f32(x[i])*inv_rms*w);
    }
  }
  return true;
}

void CpuNemoChonkBackend::prepare_rope_frequency(uint32_t head_dim,float theta) {
  const int rounding=std::fegetround();
  if(rope_cache_head_dim_==head_dim&&rope_cache_theta_==theta&&rope_cache_rounding_==rounding&&
     rope_cache_freq_.size()==head_dim/2U)return;
  const uint32_t half=head_dim/2U;
  rope_cache_freq_.resize(half);rope_cache_cos_.resize(half);rope_cache_sin_.resize(half);
  const double theta_d=static_cast<double>(theta),hd_d=static_cast<double>(head_dim);
  for(uint32_t j=0;j<half;++j) {
    const double exp_arg=static_cast<double>(2U*j)/hd_d;
    rope_cache_freq_[j]=1.0/std::pow(theta_d,exp_arg);
  }
  rope_cache_head_dim_=head_dim;rope_cache_theta_=theta;rope_cache_rounding_=rounding;
  rope_cache_valid_=false;rope_tile_count_=0;
}

void CpuNemoChonkBackend::prepare_rope_tile(uint32_t pos,uint32_t count,uint32_t head_dim,float theta) {
  const float safe_theta=(std::isfinite(theta)&&theta>1.0f)?theta:kRopeTheta;
  prepare_rope_frequency(head_dim,safe_theta);
  if(rope_tile_start_==pos&&rope_tile_count_==count)return;
  const uint32_t half=head_dim/2U;
  if(size_t(count)>SIZE_MAX/half)throw std::length_error("RoPE tile extent");
  rope_tile_count_=0; // don't expose a partial allocation
  rope_tile_cos_.resize(size_t(count)*half);rope_tile_sin_.resize(size_t(count)*half);
  for(uint32_t t=0;t<count;++t)for(uint32_t j=0;j<half;++j) {
    const double angle=double(pos+t)*rope_cache_freq_[j];
    rope_tile_cos_[size_t(t)*half+j]=static_cast<float>(std::cos(angle));
    rope_tile_sin_[size_t(t)*half+j]=static_cast<float>(std::sin(angle));
  }
  rope_tile_start_=pos;rope_tile_count_=count;
}

bool CpuNemoChonkBackend::rope_apply(float* vec,uint32_t num_heads,uint32_t head_dim,
                                    uint32_t pos,float theta) {
  if(!vec||!num_heads||!head_dim||(head_dim%2U))return false;
  const float safe_theta=(std::isfinite(theta)&&theta>1.0f)?theta:kRopeTheta;
  const uint32_t half=head_dim/2U;
  prepare_rope_frequency(head_dim,safe_theta);
  const float* cos_values;const float* sin_values;
  if(pos>=rope_tile_start_&&pos-rope_tile_start_<rope_tile_count_) {
    const size_t offset=size_t(pos-rope_tile_start_)*half;
    cos_values=rope_tile_cos_.data()+offset;sin_values=rope_tile_sin_.data()+offset;
  }else {
    if(!rope_cache_valid_||rope_cache_pos_!=pos) {
      const double pos_d=static_cast<double>(pos);
      for(uint32_t j=0;j<half;++j) {
        const double ang=pos_d*rope_cache_freq_[j];
        rope_cache_cos_[j]=static_cast<float>(std::cos(ang));
        rope_cache_sin_[j]=static_cast<float>(std::sin(ang));
      }
      rope_cache_pos_=pos;rope_cache_valid_=true;
    }
    cos_values=rope_cache_cos_.data();sin_values=rope_cache_sin_.data();
  }
  for(uint32_t h=0;h<num_heads;++h) {
    float* vh=vec+size_t(h)*head_dim;
    for(uint32_t j=0;j<half;++j) {
      const float c=cos_values[j],s=sin_values[j];
      const float a=sanitize_f32(vh[j]),b=sanitize_f32(vh[j+half]);
      vh[j]=sanitize_f32(a*c-b*s);
      vh[j+half]=sanitize_f32(a*s+b*c);
    }
  }
  return true;
}

bool CpuNemoChonkBackend::gdp_linear_step(uint32_t gdp_layer_idx,
                                          const float* x_in,
                                          const GdpStepWeights& weights,
                                          float* y_out) {
  if (!initialized_ || gdp_layer_idx >= dims_.num_gdp_layers) return false;
  if (!x_in || !y_out)return false;
  auto& layer_state = gdp_states_[gdp_layer_idx];
  const uint32_t dim = dims_.dim;
  const uint32_t conv_k = dims_.gdp_conv_kernel;
  const uint32_t n_heads = dims_.gdp_num_v_heads;
  const uint32_t qk_dim = dims_.gdp_qk_dim;
  const uint32_t v_dim = dims_.gdp_v_dim;
  const uint32_t h_order = dims_.gdp_householder_order;
  using PG=cpu::PackedGgufGdpWeights;
  const auto* pw=weights.packed_wire;
  const auto conv=resolve_projection(weights.conv_weight,pw,&PG::conv,dim,conv_k);
  const auto q=resolve_projection(weights.w_q,pw,&PG::q,n_heads*qk_dim,dim);
  const auto kproj=resolve_projection(weights.w_k_h3,pw,&PG::k_h3,n_heads*h_order*qk_dim,dim);
  const auto vproj=resolve_projection(weights.w_v_h3,pw,&PG::v_h3,n_heads*h_order*v_dim,dim);
  const auto beta_proj=resolve_projection(weights.w_beta_h3,pw,&PG::beta_h3,n_heads*h_order,dim);
  const auto decay=resolve_projection(weights.w_decay,pw,&PG::decay,n_heads,dim);
  const auto z=resolve_projection(weights.w_z_gate,pw,&PG::z_gate,n_heads*v_dim,dim);
  const auto out=resolve_projection(weights.w_out,pw,&PG::out,dim,n_heads*v_dim);
  if(!conv.valid()||!q.valid()||!kproj.valid()||!vproj.valid()||!beta_proj.valid()||
     !decay.valid()||!z.valid()||!out.valid()||
     !prepare_projection_scratch(scratch_wire_row_,{conv,q,kproj,vproj,beta_proj,decay,z,out}))return false;

  if(!preserve_gdp_layer(gdp_layer_idx))return false;
  // Stage 1: Depthwise causal conv4 recurrence (matches nemochonk_gdp_householder3_gfx1101.hip)
  for (uint32_t c = 0U; c < dim; ++c) {
    float* cs = layer_state.conv_state.data() + static_cast<size_t>(c) * conv_k;
    const float* cw=nullptr;
    if(conv.packed) {
      if(!conv.packed->decode_row(c,std::span<float>(scratch_wire_row_).first(conv_k)))return false;
      cw=scratch_wire_row_.data();
    }else cw=conv.fp32+size_t(c)*conv_k;
    for (uint32_t j = 0U; j + 1U < conv_k; ++j) {
      cs[j] = sanitize_f32(cs[j + 1U]);
    }
    cs[conv_k - 1U] = sanitize_f32(x_in[c]);

    double acc = (weights.conv_bias != nullptr) ? static_cast<double>(sanitize_f32(weights.conv_bias[c]))
                                                : 0.0;
    for (uint32_t j = 0U; j < conv_k; ++j) {
      acc += static_cast<double>(sanitize_f32(cw[j])) * static_cast<double>(cs[j]);
    }
    const float pre = std::isfinite(acc) ? static_cast<float>(acc) : 0.0f;
    scratch_conv_out_[c] = weights.conv_apply_silu ? safe_silu_f32(pre) : pre;
  }

  // Stage 2: Linear projections from conv output. Reuse the resident
  // packed rows without whole-matrix widening, including mixed precisions.
  const float* x=scratch_conv_out_.data();
  if(!q.project(x,scratch_q_.data(),scratch_wire_row_) ||
     !kproj.project(x,scratch_k_h3_.data(),scratch_wire_row_) ||
     !vproj.project(x,scratch_v_h3_.data(),scratch_wire_row_) ||
     !beta_proj.project(x,scratch_beta_h3_.data(),scratch_wire_row_) ||
     !decay.project(x,scratch_decay_.data(),scratch_wire_row_) ||
     !z.project(x,scratch_z_gate_.data(),scratch_wire_row_))return false;

  gdp_recurrence(layer_state,weights,scratch_q_,scratch_k_h3_,scratch_v_h3_,
                 scratch_beta_h3_,scratch_decay_,scratch_z_gate_,scratch_gdp_heads_);
  // Stage 4: Output projection back to [dim]
  if(!out.project(scratch_gdp_heads_.data(),y_out,scratch_wire_row_))return false;
  ++state_epoch_;
  return true;
}


void CpuNemoChonkBackend::gdp_recurrence(
    GdpLayerState& layer_state,const GdpStepWeights& weights,
    std::span<const float> q_values,std::span<const float> k_values,
    std::span<const float> v_values,std::span<const float> beta_values,
    std::span<const float> decay_values,std::span<const float> z_values,
    std::span<float> heads) {
  const uint32_t n_heads=dims_.gdp_num_v_heads,qk_dim=dims_.gdp_qk_dim,
                 v_dim=dims_.gdp_v_dim,h_order=dims_.gdp_householder_order;
  // Stage 3: Softplus decay + Householder-3 rank-3 update + readout + Mamba-2 RMSNorm+SiLU gate
  const float safe_eps = (std::isfinite(weights.rms_eps) && weights.rms_eps > 0.0f)
                             ? weights.rms_eps
                             : dims_.rms_eps;
  auto& k_hat = scratch_gdp_k_hat_;
  auto& o_vec = scratch_gdp_o_vec_;

  for (uint32_t h = 0U; h < n_heads; ++h) {
    const float d_scale = (weights.decay_scale != nullptr) ? weights.decay_scale[h] : 1.0f;
    const float alpha = safe_softplus_decay_f32(decay_values[h], d_scale);

    float* S = layer_state.recurrent_state.data() +
               static_cast<size_t>(h) * static_cast<size_t>(v_dim) * static_cast<size_t>(qk_dim);

    // Materialize all normalized keys/betas once per head, then keep each
    // recurrent row resident across decay, the ordered reflections and readout.
    // Rows are independent; every row retains its original FP operation order.
    auto& betas=scratch_gdp_beta_;
    auto& live=scratch_gdp_live_;live.clear();
    for(uint32_t r=0;r<h_order;++r) {
      const float raw_beta = sanitize_f32(beta_values[static_cast<size_t>(h) * h_order + r]);
      betas[r]=0.0f;
      if(raw_beta<=0.0f) continue; // an inactive reflection needs no key norm
      const float* kr=k_values.data()+(size_t(h)*h_order+r)*qk_dim;
      double norm_sq=0.0;
      for(uint32_t k=0;k<qk_dim;++k) {
        const float val=kr[k]; // projection output is already finite
        norm_sq+=static_cast<double>(val)*static_cast<double>(val);
      }
      if(!(norm_sq>static_cast<double>(kKeyNormEps)) || !std::isfinite(norm_sq))continue;
      live.push_back(r);
      betas[r]=std::clamp(raw_beta,0.0f,2.0f);
      const float inv_norm=1.0f/static_cast<float>(std::sqrt(norm_sq));
      for(uint32_t k=0;k<qk_dim;++k) k_hat[size_t(r)*qk_dim+k]=kr[k]*inv_norm;
    }
    const float* qh=q_values.data()+size_t(h)*qk_dim;
    double sum_sq=0.0;
    for(uint32_t v=0;v<v_dim;++v) {
      float* row=S+size_t(v)*qk_dim;
      for(uint32_t k=0;k<qk_dim;++k) row[k]=sanitize_f32(row[k])*alpha;
      for(uint32_t r:live) {
        const float beta=betas[r];
        const float* key=k_hat.data()+size_t(r)*qk_dim;
        // Normalized keys and decayed/updated state are finite by construction.
        const float pred=dot_finite_f32(key,row,qk_dim);
        const float* vr=v_values.data()+(size_t(h)*h_order+r)*v_dim;
        const float delta=beta*(vr[v] - pred);
        for(uint32_t k=0;k<qk_dim;++k) row[k]=sanitize_f32(row[k]+key[k]*delta);
      }
      const float ov=dot_finite_f32(row,qh,qk_dim);
      o_vec[v]=ov;
      sum_sq+=static_cast<double>(ov)*static_cast<double>(ov);
    }

    // Mamba-2 RMSNorm + SiLU output gate
    const float inv_rms = static_cast<float>(
        1.0 / std::sqrt((sum_sq / static_cast<double>(v_dim)) + static_cast<double>(safe_eps)));
    const float* zh = z_values.data() + static_cast<size_t>(h) * v_dim;
    float* out_h = heads.data() + static_cast<size_t>(h) * v_dim;
    for (uint32_t v = 0U; v < v_dim; ++v) {
      const float rw = (weights.rms_weight != nullptr) ? sanitize_f32(weights.rms_weight[v]) : 1.0f;
      const float g = safe_silu_f32(zh[v]);
      out_h[v] = sanitize_f32((o_vec[v] * inv_rms * rw) * g);
    }
  }

}

bool CpuNemoChonkBackend::gdp_linear_batch(uint32_t layer,std::span<const float> inputs,
                                      const GdpStepWeights& weights,std::span<float> outputs) {
  if(!initialized_||layer>=dims_.num_gdp_layers||inputs.empty()||
     inputs.size()%dims_.dim||outputs.size()!=inputs.size())return false;
  const size_t count=inputs.size()/dims_.dim;
  if(count==1)return gdp_linear_step(layer,inputs.data(),weights,outputs.data());
  const std::less<const void*> lt{};
  if(lt(inputs.data(),outputs.data()+outputs.size())&&lt(outputs.data(),inputs.data()+inputs.size()))return false;
  const uint32_t dim=dims_.dim,conv_k=dims_.gdp_conv_kernel,
    n_heads=dims_.gdp_num_v_heads,qk_dim=dims_.gdp_qk_dim,v_dim=dims_.gdp_v_dim,h_order=dims_.gdp_householder_order;
  using PG=cpu::PackedGgufGdpWeights;
  const auto* pw=weights.packed_wire;
  const auto conv=resolve_projection(weights.conv_weight,pw,&PG::conv,dim,conv_k);
  const auto q=resolve_projection(weights.w_q,pw,&PG::q,n_heads*qk_dim,dim);
  const auto kproj=resolve_projection(weights.w_k_h3,pw,&PG::k_h3,n_heads*h_order*qk_dim,dim);
  const auto vproj=resolve_projection(weights.w_v_h3,pw,&PG::v_h3,n_heads*h_order*v_dim,dim);
  const auto beta_proj=resolve_projection(weights.w_beta_h3,pw,&PG::beta_h3,n_heads*h_order,dim);
  const auto decay=resolve_projection(weights.w_decay,pw,&PG::decay,n_heads,dim);
  const auto z=resolve_projection(weights.w_z_gate,pw,&PG::z_gate,n_heads*v_dim,dim);
  const auto out=resolve_projection(weights.w_out,pw,&PG::out,dim,n_heads*v_dim);
  if(!conv.valid()||!q.valid()||!kproj.valid()||!vproj.valid()||!beta_proj.valid()||
     !decay.valid()||!z.valid()||!out.valid()||
     !prepare_projection_scratch(scratch_wire_row_,{conv,q,kproj,vproj,beta_proj,decay,z,out}))return false;
  const uint32_t widths[]={dim,q.rows,kproj.rows,vproj.rows,beta_proj.rows,decay.rows,z.rows,out.cols};
  try {
    for(size_t i=0;i<8;++i) {
      if(count>SIZE_MAX/widths[i])return false;
      scratch_gdp_batch_[i].resize(count*widths[i]);
    }
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  if(!preserve_gdp_layer(layer))return false;
  auto& state=gdp_states_[layer];
  // A conv weight row and its recurrent history remain resident across
  // the causal token tile. Each channel retains its original operation order.
  for(uint32_t c=0;c<dim;++c) {
    float* cs=state.conv_state.data()+size_t(c)*conv_k;
    const float* cw;
    if(conv.packed) {
      if(!conv.packed->decode_row(c,std::span<float>(scratch_wire_row_).first(conv_k)))return false;
      cw=scratch_wire_row_.data();
    }else cw=conv.fp32+size_t(c)*conv_k;
    const double bias=weights.conv_bias?double(sanitize_f32(weights.conv_bias[c])):0.0;
    // Read each convolution window in original lag order. The history is
    // immutable during the tile: write only its final suffix, not conv_k
    // shifts and stores for every input token.
    for(size_t t=0;t<count;++t) {
      double acc=bias;
      const uint32_t old=t<conv_k-1U?conv_k-1U-static_cast<uint32_t>(t):0U;
      for(uint32_t j=0;j<old;++j)
        acc+=double(sanitize_f32(cw[j]))*double(sanitize_f32(cs[conv_k-old+j]));
      const size_t first=t-(conv_k-old-1U);
      for(uint32_t j=old;j<conv_k;++j)
        acc+=double(sanitize_f32(cw[j]))*double(sanitize_f32(inputs[(first+(j-old))*dim+c]));
      const float pre=std::isfinite(acc)?static_cast<float>(acc):0.0f;
      scratch_gdp_batch_[0][t*dim+c]=weights.conv_apply_silu?safe_silu_f32(pre):pre;
    }
    const size_t tail=std::min<size_t>(count,conv_k), old=conv_k-tail;
    for(size_t j=0;j<old;++j)cs[j]=sanitize_f32(cs[j+tail]);
    for(size_t j=0;j<tail;++j)cs[old+j]=sanitize_f32(inputs[(count-tail+j)*dim+c]);
  }
  const CpuProjection projs[]={q,kproj,vproj,beta_proj,decay,z};
  for(size_t i=0;i<6;++i)
    if(!projs[i].project_batch(scratch_gdp_batch_[0],scratch_gdp_batch_[i+1],scratch_wire_row_))return false;
  for(size_t t=0;t<count;++t) {
    auto row=[&](size_t i){return std::span<float>(scratch_gdp_batch_[i]).subspan(t*widths[i],widths[i]);};
    gdp_recurrence(state,weights,row(1),row(2),row(3),row(4),row(5),row(6),row(7));
    ++state_epoch_;
  }
  return out.project_batch(scratch_gdp_batch_[7],outputs,scratch_wire_row_);
}

bool CpuNemoChonkBackend::dsa_sparse_mqa_step(uint32_t dsa_layer_idx,
                                              uint32_t pos,
                                              const float* x_in,
                                              const DsaStepWeights& weights,
                                              float* y_out,
                                              DsaStepDiagnostics* diag_out) {
  if (!initialized_ || dsa_layer_idx >= dims_.num_dsa_layers || pos >= max_ctx_) return false;
  if (!x_in || !y_out)return false;
  auto& cache=dsa_kv_[dsa_layer_idx];
  if(append_checkpoint_active_ && pos<append_saved_lengths_[dsa_layer_idx])return false;
  const uint32_t new_len=pos+1U; // overwriting a row invalidates its future suffix
  const bool sparse_select=new_len>dims_.dsa_top_k;
  if(pos>cache.seq_len)return false;

  const uint32_t dim = dims_.dim;
  const uint32_t n_heads = dims_.dsa_num_heads;
  const uint32_t head_dim = dims_.dsa_head_dim;
  const uint32_t idx_heads = dims_.dsa_indexer_heads;
  const uint32_t idx_dim = dims_.dsa_indexer_head_dim;
  auto& active_index_heads=scratch_dsa_active_index_heads_;
  active_index_heads.clear();
  if(sparse_select) {
    for(uint32_t ih=0;ih<idx_heads;++ih) {
      const float w=weights.idx_head_weights?sanitize_f32(weights.idx_head_weights[ih]):1.0f;
      scratch_dsa_index_weights_[ih]=w;
      if(w!=0.0f)active_index_heads.push_back(ih);
    }
  }
  bool score_indexer=sparse_select&&!active_index_heads.empty();

  using PD=cpu::PackedGgufDsaWeights;
  const auto* pw=weights.packed_wire;
  const auto qproj=resolve_projection(weights.w_q,pw,&PD::q,n_heads*head_dim,dim);
  const auto kproj=resolve_projection(weights.w_k,pw,&PD::k,head_dim,dim);
  const auto vproj=resolve_projection(weights.w_v,pw,&PD::v,head_dim,dim);
  const auto oproj=resolve_projection(weights.w_o,pw,&PD::o,dim,n_heads*head_dim);
  const auto iq=resolve_projection(weights.w_idx_q,pw,&PD::idx_q,idx_heads*idx_dim,dim);
  const auto ik=resolve_projection(weights.w_idx_k,pw,&PD::idx_k,idx_dim,dim);
  const bool need_q=std::min(new_len,dims_.dsa_top_k)>1;
  if(((need_q||qproj.present())&&!qproj.valid())||!kproj.valid()||!vproj.valid()||!oproj.valid()||!ik.valid()||
     (score_indexer&&!iq.valid()) ||
     !prepare_projection_scratch(scratch_wire_row_,{qproj,kproj,vproj,oproj,ik,score_indexer?iq:CpuProjection{}})||
     !ensure_dsa_rows(cache,new_len))return false;

  // Stage 1: Decode rows in the actual Q/K/V and indexer tensor formats.
  // Indexer Q remains genuinely unused while the causal set fits Top-K.
  if((need_q&&!qproj.project(x_in,scratch_dsa_q_.data(),scratch_wire_row_)) ||
     !kproj.project(x_in,scratch_dsa_k_.data(),scratch_wire_row_) ||
     !vproj.project(x_in,scratch_dsa_v_.data(),scratch_wire_row_) ||
     !ik.project(x_in,scratch_dsa_idx_k_.data(),scratch_wire_row_))return false;
  if(score_indexer) {
    if(active_index_heads.size()==idx_heads) {
      if(!iq.project(x_in,scratch_dsa_idx_q_.data(),scratch_wire_row_))return false;
    }else {
      // Indexer Q has one contiguous row group per head. Inactive
      // groups never contribute a score; avoid their projection too.
      for(uint32_t h:active_index_heads) {
        const uint32_t first=h*idx_dim;
        float* dst=scratch_dsa_idx_q_.data()+first;
        if(iq.packed) {
          const auto view=iq.packed->subrows(first,idx_dim);
          if(!view.gemv(std::span<const float>(x_in,dim),std::span<float>(dst,idx_dim),scratch_wire_row_))return false;
        }else gemv_f32(iq.fp32+size_t(first)*dim,x_in,dst,idx_dim,dim);
      }
    }
  }

  if(!dsa_attention(cache,pos,weights,scratch_dsa_q_,scratch_dsa_k_,scratch_dsa_v_,
                    scratch_dsa_idx_q_,scratch_dsa_idx_k_,scratch_dsa_attn_,
                    score_indexer))return false;
  // Stage 7: Output projection back to [dim]
  if(!oproj.project(scratch_dsa_attn_.data(),y_out,scratch_wire_row_))return false;

  if (diag_out != nullptr) {
    diag_out->seq_len = new_len;
    diag_out->selected_count = std::min(new_len,dims_.dsa_top_k);
    if(score_indexer)diag_out->selected_positions=scratch_dsa_selected_;
    else {
      diag_out->selected_positions.resize(diag_out->selected_count);
      std::iota(diag_out->selected_positions.begin(),diag_out->selected_positions.end(),0U);
    }
  }
  ++state_epoch_;
  return true;
}


bool CpuNemoChonkBackend::dsa_attention(DsaLayerKvCache& cache,uint32_t pos,
                                     const DsaStepWeights& weights,
                                     std::span<float> q_values,std::span<float> k_values,
                                     std::span<const float> v_values,std::span<const float> iq_values,
                                     std::span<const float> ik_values,std::span<float> heads,
                                     bool& score_indexer,size_t compact_iq_stride) {
  const uint32_t new_len=pos+1,n_heads=dims_.dsa_num_heads,head_dim=dims_.dsa_head_dim,
                 idx_dim=dims_.dsa_indexer_head_dim;
  const auto& active_index_heads=scratch_dsa_active_index_heads_;
  // Stage 2: Apply RoPE (theta = dims_.rope_theta == 10000) to Q and single-KV-head K
  if (weights.apply_rope) {
    if (std::min(new_len,dims_.dsa_top_k)>1 &&
        !rope_apply(q_values.data(), n_heads, head_dim, pos, dims_.rope_theta)) return false;
    if (!rope_apply(k_values.data(), 1U, head_dim, pos, dims_.rope_theta)) return false;
  }

  // Stage 3: Write K, V, Indexer K into KV cache at `pos` (reject sparse gaps > cache.seq_len)
  if (opts_.fp8_dsa_kv) {
    quantize_finite_vec_fp8_e4m3fn(k_values.data(), head_dim,
                            cache.k_fp8.data() + static_cast<size_t>(pos) * head_dim,
                            &cache.k_scales[pos]);
    quantize_finite_vec_fp8_e4m3fn(v_values.data(), head_dim,
                            cache.v_fp8.data() + static_cast<size_t>(pos) * head_dim,
                            &cache.v_scales[pos]);
    quantize_finite_vec_fp8_e4m3fn(ik_values.data(), idx_dim,
                            cache.idx_k_fp8.data() + static_cast<size_t>(pos) * idx_dim,
                            &cache.idx_k_scales[pos]);
  } else {
    std::copy_n(k_values.data(), head_dim,
                cache.k_f32.data() + static_cast<size_t>(pos) * head_dim);
    std::copy_n(v_values.data(), head_dim,
                cache.v_f32.data() + static_cast<size_t>(pos) * head_dim);
    std::copy_n(ik_values.data(), idx_dim,
                cache.idx_k_f32.data() + static_cast<size_t>(pos) * idx_dim);
  }

  const uint32_t old_len=cache.seq_len;
  cache.seq_len = new_len;
  if (new_len < old_len && old_len == seq_len_) {
    seq_len_=new_len;
    for(const auto& layer:dsa_kv_) seq_len_=std::max(seq_len_,layer.seq_len);
  } else seq_len_=std::max(seq_len_,new_len);

  // Stage 4: Indexer scores are unnecessary while every causal position
  // fits in the selected set. Still store indexer K for subsequent long turns.
  auto& selected=scratch_dsa_selected_;
  // A dense/tied prefix has implicit positions 0..ns-1; materialize
  // them only for an explicit diagnostic, not for each head/token.
  const auto iq_head=[&](size_t i) {
    return iq_values.data()+(compact_iq_stride ? i*compact_iq_stride :
                             size_t(active_index_heads[i])*idx_dim);
  };
  // A zero projected query proves all sanitized index scores tie. Physical
  // keys/values still get appended and diagnostics retain the exact IDs.
  if(score_indexer) {
    bool nonzero=false;
    for(size_t i=0;i<active_index_heads.size()&&!nonzero;++i) {
      const auto* q=iq_head(i);
      nonzero=std::any_of(q,q+idx_dim,[](float x){return x!=0.0f;});
    }
    score_indexer=nonzero;
  }
  if (score_indexer) {
  scratch_dsa_frontier_.reset(dims_.dsa_top_k);
  auto& idx_k_deq = scratch_dsa_idx_k_deq_;
  for (uint32_t t = 0U; t < new_len; ++t) {
    const float* idx_k_ptr = nullptr;
    if (opts_.fp8_dsa_kv) {
      const uint8_t* kp = cache.idx_k_fp8.data() + static_cast<size_t>(t) * idx_dim;
      const float k_sc = cache.idx_k_scales[t];
      for (uint32_t d = 0U; d < idx_dim; ++d) {
        idx_k_deq[d] = sanitize_f32(fp8_e4m3fn_to_f32(kp[d]) * k_sc);
      }
      idx_k_ptr = idx_k_deq.data();
    } else {
      const float* kp=cache.idx_k_f32.data()+size_t(t)*idx_dim;
      if(cache.idx_f32_finite)idx_k_ptr=kp;
      else {
        for(uint32_t d=0;d<idx_dim;++d)idx_k_deq[d]=sanitize_f32(kp[d]);
        idx_k_ptr=idx_k_deq.data();
      }
    }

    float total_score = 0.0f;
    for(size_t i=0;i<active_index_heads.size();++i) {
      const uint32_t ih=active_index_heads[i];
      const float* iq=iq_head(i);
      float d_dot = dot_finite_f32(iq, idx_k_ptr, idx_dim);
      if (weights.indexer_use_relu) d_dot = std::fmax(0.0f, d_dot);
      const float w_ih = scratch_dsa_index_weights_[ih];
      total_score += w_ih * d_dot;
    }
    scratch_dsa_frontier_.push(t,sanitize_f32(total_score));
  }

  // Stage 5: Hard Top-K sparse position selection (never full-context dense beyond dsa_top_k)
  scratch_dsa_frontier_.finish(selected);
  }

  // Stage 6: Single-KV-head MQA sparse gather attention over ONLY `selected` positions
  const float sm_scale = (weights.sm_scale > 0.0f && std::isfinite(weights.sm_scale))
                             ? weights.sm_scale
                             : (1.0f / std::sqrt(static_cast<float>(head_dim)));

  auto& k_deq=scratch_dsa_k_deq_;
  auto& v_deq=scratch_dsa_v_deq_;
  auto& attn_logits=scratch_dsa_attn_logits_;
  const size_t ns=std::min(new_len,dims_.dsa_top_k);
  const auto position=[&](size_t i){return score_indexer?selected[i]:static_cast<uint32_t>(i);};
  if(ns==1) {
    // Softmax of one finite (sanitized) score is exactly 1. Read the
    // stored value (including actual FP8 rounding), not the input V.
    const uint32_t row=position(0);
    for(uint32_t d=0;d<head_dim;++d) {
      const size_t at=size_t(row)*head_dim+d;
      const float v=opts_.fp8_dsa_kv?fp8_e4m3fn_to_f32(cache.v_fp8[at])*cache.v_scales[row]:
                    sanitize_f32(cache.v_f32[at]);
      heads[d]=sanitize_f32(0.0f+v);
    }
    for(uint32_t h=1;h<n_heads;++h)std::copy_n(heads.data(),head_dim,heads.data()+size_t(h)*head_dim);
    return true;
  }
  attn_logits.resize(size_t(n_heads)*ns);
  auto& maxima=scratch_dsa_max_logits_;
  std::fill(maxima.begin(),maxima.end(),-std::numeric_limits<float>::infinity());
  std::fill(heads.begin(),heads.end(),0.0f);
  // MQA shares K/V across all query heads. Decode each selected row once;
  // every head keeps its original per-position reduction order.
  for(size_t si=0;si<ns;++si) {
    const uint32_t t=position(si);
    const float* key;
    if(opts_.fp8_dsa_kv) {
      const uint8_t* kp=cache.k_fp8.data()+size_t(t)*head_dim;
      const float sc=cache.k_scales[t];
      for(uint32_t d=0;d<head_dim;++d) k_deq[d]=sanitize_f32(fp8_e4m3fn_to_f32(kp[d])*sc);
      key=k_deq.data();
    } else {
      const float* kp=cache.k_f32.data()+size_t(t)*head_dim;
      if(cache.k_f32_finite)key=kp;
      else {
        for(uint32_t d=0;d<head_dim;++d)k_deq[d]=sanitize_f32(kp[d]);
        key=k_deq.data();
      }
    }
    for(uint32_t h=0;h<n_heads;++h) {
      const float* q=q_values.data()+size_t(h)*head_dim;
      const float sc=sanitize_f32(dot_finite_f32(q,key,head_dim)*sm_scale);
      attn_logits[size_t(h)*ns+si]=sc;
      if(sc>maxima[h]) maxima[h]=sc;
    }
  }
  for(uint32_t h=0;h<n_heads;++h) {
    float* scores=attn_logits.data()+size_t(h)*ns;
    double sum_exp=0.0;
    for(size_t si=0;si<ns;++si) {
      const float w=std::exp(scores[si]-maxima[h]);
      scores[si]=w; sum_exp+=static_cast<double>(w);
    }
    // Keep unnormalized exp scores resident. Form exactly the same
    // FP32 probability on first use instead of another full read/write.
    scratch_dsa_inv_sum_[h]=sum_exp>0.0 ? static_cast<float>(1.0/sum_exp) : 0.0f;
  }
  for(size_t si=0;si<ns;++si) {
    const uint32_t t=position(si);
    const float* value;
    if(opts_.fp8_dsa_kv) {
      const uint8_t* vp=cache.v_fp8.data()+size_t(t)*head_dim;
      const float sc=cache.v_scales[t];
      for(uint32_t d=0;d<head_dim;++d) v_deq[d]=fp8_e4m3fn_to_f32(vp[d])*sc;
      value=v_deq.data();
    } else {
      const float* vp=cache.v_f32.data()+size_t(t)*head_dim;
      if(cache.v_f32_finite)value=vp;
      else {
        for(uint32_t d=0;d<head_dim;++d)v_deq[d]=sanitize_f32(vp[d]);
        value=v_deq.data();
      }
    }
    for(uint32_t h=0;h<n_heads;++h) {
      const float prob=attn_logits[size_t(h)*ns+si]*scratch_dsa_inv_sum_[h];
      float* out_h=heads.data()+size_t(h)*head_dim;
      for(uint32_t d=0;d<head_dim;++d) out_h[d]=sanitize_f32(out_h[d]+prob*value[d]);
    }
  }

  return true;
}

bool CpuNemoChonkBackend::dsa_sparse_mqa_batch(uint32_t layer,uint32_t pos,
                                    std::span<const float> inputs,const DsaStepWeights& weights,
                                    std::span<float> outputs) {
  if(!initialized_||layer>=dims_.num_dsa_layers||pos>=max_ctx_||
     inputs.empty()||inputs.size()%dims_.dim||outputs.size()!=inputs.size())return false;
  const size_t count=inputs.size()/dims_.dim;
  if(count>max_ctx_-pos)return false;
  if(count==1)return dsa_sparse_mqa_step(layer,pos,inputs.data(),weights,outputs.data());
  const std::less<const void*> lt{};
  if(lt(inputs.data(),outputs.data()+outputs.size())&&lt(outputs.data(),inputs.data()+inputs.size()))return false;
  auto& cache=dsa_kv_[layer];
  if(pos>cache.seq_len||(append_checkpoint_active_&&pos<append_saved_lengths_[layer]))return false;
  const uint32_t dim=dims_.dim,n_heads=dims_.dsa_num_heads,head_dim=dims_.dsa_head_dim,
                 idx_heads=dims_.dsa_indexer_heads,idx_dim=dims_.dsa_indexer_head_dim;
  const uint32_t end=pos+static_cast<uint32_t>(count);
  const size_t dense_count=pos>=dims_.dsa_top_k?0:std::min<size_t>(dims_.dsa_top_k-pos,count);
  auto& active=scratch_dsa_active_index_heads_;active.clear();
  if(count>dense_count)for(uint32_t h=0;h<idx_heads;++h) {
    const float w=weights.idx_head_weights?sanitize_f32(weights.idx_head_weights[h]):1.0f;
    scratch_dsa_index_weights_[h]=w;
    if(w!=0.0f)active.push_back(h);
  }
  const size_t indexed=active.empty()?0:count-dense_count;
  using PD=cpu::PackedGgufDsaWeights;
  const auto* pw=weights.packed_wire;
  const auto q=resolve_projection(weights.w_q,pw,&PD::q,n_heads*head_dim,dim);
  const auto k=resolve_projection(weights.w_k,pw,&PD::k,head_dim,dim);
  const auto v=resolve_projection(weights.w_v,pw,&PD::v,head_dim,dim);
  const auto o=resolve_projection(weights.w_o,pw,&PD::o,dim,n_heads*head_dim);
  const auto iq=resolve_projection(weights.w_idx_q,pw,&PD::idx_q,idx_heads*idx_dim,dim);
  const auto ik=resolve_projection(weights.w_idx_k,pw,&PD::idx_k,idx_dim,dim);
  const size_t skip_q=dims_.dsa_top_k==1?count:(pos==0?1U:0U);
  if(((skip_q<count||q.present())&&!q.valid())||!k.valid()||!v.valid()||!o.valid()||!ik.valid()||(indexed&&!iq.valid())||
     !prepare_projection_scratch(scratch_wire_row_,{q,k,v,o,ik,indexed?iq:CpuProjection{}}))return false;
  const uint32_t iq_width=static_cast<uint32_t>(active.size())*idx_dim;
  const uint32_t widths[]={q.rows,k.rows,v.rows,ik.rows,iq_width,o.cols};
  try {
    for(size_t i=0;i<6;++i) {
      const size_t n=i==4?indexed:(i==0?count-skip_q:count);
      if(n && (!widths[i] || n>SIZE_MAX/widths[i]))return false;
      scratch_dsa_batch_[i].resize(n*widths[i]);
    }
    if(weights.apply_rope) {
      if(head_dim%2U)return false;
      prepare_rope_tile(pos,static_cast<uint32_t>(count),head_dim,dims_.rope_theta);
    }
    // One capacity check and allocation per tile, not one per token.
    if(!ensure_dsa_rows(cache,end))return false;
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  const CpuProjection projs[]={q,k,v,ik};
  if(skip_q<count && !q.project_batch(inputs.subspan(skip_q*dim),scratch_dsa_batch_[0],scratch_wire_row_))return false;
  for(size_t i=1;i<4;++i)
    if(!projs[i].project_batch(inputs,scratch_dsa_batch_[i],scratch_wire_row_))return false;
  if(indexed) {
    const auto sparse_inputs=inputs.subspan(dense_count*dim);
    if(active.size()==idx_heads) {
      if(!iq.project_batch(sparse_inputs,scratch_dsa_batch_[4],scratch_wire_row_))return false;
    } else {
      // Project only active head groups for the sparse suffix of the tile.
      for(size_t i=0;i<active.size();++i) {
        const uint32_t h=active[i];
        const auto sub=iq.packed?iq.packed->subrows(h*idx_dim,idx_dim):cpu::PackedGgufCpuMatrixView{};
        const CpuProjection head{iq.fp32?iq.fp32+size_t(h)*idx_dim*dim:nullptr,
                               iq.packed?&sub:nullptr,idx_dim,dim};
        auto dst=std::span<float>(scratch_dsa_batch_[4]).subspan(i*indexed*idx_dim,indexed*idx_dim);
        if(!head.project_batch(sparse_inputs,dst,scratch_wire_row_))return false;
      }
    }
  }
  for(size_t t=0;t<count;++t) {
    auto row=[&](size_t i,size_t index){return std::span<float>(scratch_dsa_batch_[i]).subspan(index*widths[i],widths[i]);};
    bool score=indexed&&t>=dense_count;
    const size_t stride=score && active.size()!=idx_heads?indexed*idx_dim:0;
    const auto iq_row=!score?std::span<float>{}:stride?
        std::span<float>(scratch_dsa_batch_[4]).subspan((t-dense_count)*idx_dim):row(4,t-dense_count);
    if(!dsa_attention(cache,pos+static_cast<uint32_t>(t),weights,t<skip_q?std::span<float>{}:row(0,t-skip_q),row(1,t),row(2,t),
                      iq_row,row(3,t),row(5,t),score,stride))return false;
    ++state_epoch_;
  }
  return o.project_batch(scratch_dsa_batch_[5],outputs,scratch_wire_row_);
}

bool CpuNemoChonkBackend::run_parallel_packed_experts(
    const MoeStepWeights& weights,const std::array<RoutedExpertPick,kMoeTopK>& picks,
    uint32_t top_k,uint32_t latent,uint32_t hidden) {
  std::array<uint32_t,kMoeTopK> active{};
  uint32_t active_count=0;
  for(uint32_t p=0;p<top_k;++p)
    if(sanitize_f32(picks[p].weight)!=0.0f)active[active_count++]=p;
  if(active_count<2||opts_.cpu_threads==1)return false;
  const uint32_t hardware=std::max(1U,std::thread::hardware_concurrency());
  const uint32_t wanted=std::min(top_k,opts_.cpu_threads?opts_.cpu_threads:hardware);
  const uint64_t per_expert=uint64_t(latent)*hidden;
  // Auto only dispatches enough work to amortize the barrier. An explicit
  // thread request remains honored for every valid shape.
  if(wanted<2||(opts_.cpu_threads==0&&per_expert<(1ULL<<20)/active_count))return false;
  try {
    if(!packed_expert_pool_||packed_expert_pool_->num_threads()!=wanted) {
      auto staged=std::make_unique<strata::common::StaticThreadPool>(wanted);
      packed_worker_scratch_.resize(wanted);
      packed_expert_pool_=std::move(staged);
    }
    const size_t stride=(size_t(latent)+15)/16*16+16; // gap prevents false sharing even with unaligned base
    if(stride>std::numeric_limits<size_t>::max()/top_k)return false;
    packed_pick_stride_=stride;
    if(packed_pick_outputs_.size()<size_t(top_k)*stride)packed_pick_outputs_.resize(size_t(top_k)*stride);
    const uint32_t workers=std::min(wanted,active_count);
    for(uint32_t w=0;w<workers;++w) {
      auto& s=packed_worker_scratch_[w];
      s.hidden.resize(hidden);
      if(s.row.size()<std::max(latent,hidden))s.row.resize(std::max(latent,hidden));
    }
    std::fenv_t caller_env;
    if(std::fegetenv(&caller_env)!=0){++packed_parallel_fallbacks_;return false;}
    std::atomic<bool> ok{true};
    packed_expert_pool_->parallel_for_static_with_worker(active_count,[&](uint32_t worker,uint32_t begin,uint32_t end) {
      std::fenv_t previous;
      if(std::fegetenv(&previous)!=0||std::fesetenv(&caller_env)!=0) {
        ok.store(false,std::memory_order_relaxed);
        return;
      }
      struct RestoreEnv {
        std::fenv_t previous;
        ~RestoreEnv(){(void)std::fesetenv(&previous);}
      } restore{previous};
      auto& scratch=packed_worker_scratch_[worker];
      for(uint32_t j=begin;j<end;++j) {
        const uint32_t p=active[j];
        const auto& e=weights.packed_cpu_experts[picks[p].expert_id];
        auto output=std::span<float>(packed_pick_outputs_).subspan(size_t(p)*stride,latent);
        if(!e.up.gemv(scratch_moe_latent_in_,scratch.hidden,scratch.row)) {
          ok.store(false,std::memory_order_relaxed);return;
        }
        for(float& x:scratch.hidden)x=squared_relu_tanh_clamp16(x);
        if(!e.down.gemv(scratch.hidden,output,scratch.row)) {
          ok.store(false,std::memory_order_relaxed);return;
        }
      }
    });
    if(!ok.load(std::memory_order_relaxed)){++packed_parallel_fallbacks_;return false;}
    ++packed_parallel_dispatches_;
    return true;
  }catch(const std::exception&){
    // Same explicit CPU physical row path, only serial. Expose the failed
    // parallel dispatch; never claim GPU execution or change arithmetic.
    ++packed_parallel_fallbacks_;
    return false;
  }
}

static std::array<RoutedExpertPick,kMoeTopK> cpu_moe_route(
    const float* logits,const MoeStepWeights& weights,uint32_t num_experts,uint32_t top_k) {
  auto picks = num_experts < kMoeTopK
      ? route_topk_normalized_sigmoid(logits,weights.router_load_balance_bias,
                                     num_experts,top_k,weights.routed_scale)
      : route_512_top10_normalized_sigmoid(logits,weights.router_load_balance_bias,
                                          num_experts,weights.routed_scale);
  if (top_k < kMoeTopK && num_experts >= kMoeTopK) {
    double sum_w = 0.0;
    for (uint32_t p = 0U; p < top_k; ++p) sum_w += static_cast<double>(picks[p].weight);
    const double scale = (sum_w > 0.0) ? (static_cast<double>(weights.routed_scale) / sum_w) : 0.0;
    for (uint32_t p = 0U; p < top_k; ++p) picks[p].weight = static_cast<float>(picks[p].weight * scale);
    for (uint32_t p = top_k; p < kMoeTopK; ++p) picks[p] = RoutedExpertPick{};
  }

  return picks;
}

bool CpuNemoChonkBackend::moe_512_top10_step(uint32_t moe_layer_idx,
                                             const float* x_in,
                                             const MoeStepWeights& weights,
                                             float* y_out,
                                             MoeStepDiagnostics* diag_out) {
  return moe_step_routed(moe_layer_idx,x_in,weights,y_out,diag_out,nullptr);
}

bool CpuNemoChonkBackend::moe_step_routed(uint32_t moe_layer_idx,const float* x_in,
    const MoeStepWeights& weights,float* y_out,MoeStepDiagnostics* diag_out,
    const std::array<RoutedExpertPick,kMoeTopK>* preselected) {
  if (!initialized_ || moe_layer_idx >= dims_.num_moe_layers) return false;
  if (!x_in || !y_out || (!weights.routed_experts && weights.packed_cpu_experts.empty())) {
    return false;
  }

  const uint32_t dim = dims_.dim;
  const uint32_t num_experts =
      (weights.num_routed_experts != 0U) ? weights.num_routed_experts : dims_.moe_num_routed_experts;
  const uint32_t top_k = std::min<uint32_t>(dims_.moe_top_k, kMoeTopK);
  if (top_k == 0U || num_experts < top_k || num_experts > kMoeNumRoutedExperts) return false;
  const bool wire_cpu=!weights.packed_cpu_experts.empty();
  if(wire_cpu && weights.packed_cpu_experts.size()<num_experts)return false;

  const uint32_t latent_dim = dims_.moe_expert_latent_dim;
  const uint32_t expert_hidden = dims_.moe_expert_hidden_dim;
  const uint32_t sh_hidden=weights.shared_hidden_dim?weights.shared_hidden_dim:expert_hidden;
  using PM=cpu::PackedGgufMoeWeights;
  const auto* pw=weights.packed_wire;
  const auto router=resolve_projection(weights.w_router,pw,&PM::router,num_experts,dim);
  const auto ld=resolve_projection(weights.w_latent_down,pw,&PM::latent_down,latent_dim,dim);
  const auto lu=resolve_projection(weights.w_latent_up,pw,&PM::latent_up,dim,latent_dim);
  const auto su=resolve_projection(weights.w_shared_up,pw,&PM::shared_up,sh_hidden,dim);
  const auto sd=resolve_projection(weights.w_shared_down,pw,&PM::shared_down,dim,sh_hidden);
  const bool has_shared=su.present()&&sd.present();
  if(!router.valid()||!ld.valid()||!lu.valid() ||
     ((su.packed||sd.packed)&&su.present()!=sd.present()) || (has_shared&&(!su.valid()||!sd.valid())) ||
     !prepare_projection_scratch(scratch_wire_row_,{router,ld,lu,su,sd}))return false;

  // Stage 1: Router logits + NORMALIZED_SIGMOID Top-10 selection
  std::array<RoutedExpertPick,kMoeTopK> own_picks;
  if(!preselected) {
    scratch_moe_logits_.resize(num_experts);
    if(!router.project(x_in,scratch_moe_logits_.data(),scratch_wire_row_))return false;
    own_picks=cpu_moe_route(scratch_moe_logits_.data(),weights,num_experts,top_k);
  }
  const auto& picks=preselected?*preselected:own_picks;

  if(wire_cpu)for(uint32_t p=0;p<top_k;++p) {
    if(picks[p].weight!=0.0f &&
       (picks[p].expert_id>=num_experts ||
        !weights.packed_cpu_experts[picks[p].expert_id].compatible(latent_dim,expert_hidden)))return false;
  }

  // Stage 2: Down-project into bottleneck latent space (dim -> latent_dim)
  if(!ld.project(x_in,scratch_moe_latent_in_.data(),scratch_wire_row_))return false;
  std::fill(scratch_moe_latent_accum_.begin(), scratch_moe_latent_accum_.end(), 0.0f);

  // Stage 3: Execute Top-10 routed experts via ZeroSsdExpertTierCache + ExpertDequantDotRegistry
  // (quantization-agnostic: supports built-in MXFP4/Q8_0/BlockGTQ_3_0b and any custom codec)
  auto& tier_cache = moe_tier_caches_[moe_layer_idx];
  const cpu::BottleneckExpertDims bdims{latent_dim, expert_hidden};
  uint32_t vram_hits = 0U;
  uint32_t ram_hits = 0U;
  const cpu::DotKernelEntry* hot_entry=nullptr;
  const cpu::DotKernelEntry* cold_entry=nullptr;
  const bool parallel_ready=wire_cpu&&run_parallel_packed_experts(weights,picks,top_k,latent_dim,expert_hidden);

  for (uint32_t p = 0U; p < top_k; ++p) {
    const uint16_t eid = picks[p].expert_id;
    const float route_w = sanitize_f32(picks[p].weight);
    if (eid >= num_experts) return false;

    const bool is_vram_hit = !wire_cpu && tier_cache.access(eid, weights.promote_threshold);
    if (is_vram_hit) {
      ++vram_hits;
    } else {
      ++ram_hits;
      if(wire_cpu)++packed_cpu_expert_reads_;
    }

    if (route_w == 0.0f) continue;

    const float* expert_out=scratch_moe_expert_out_.data();
    if(parallel_ready) {
      expert_out=packed_pick_outputs_.data()+size_t(p)*packed_pick_stride_;
    }else if(wire_cpu) {
      const auto& e=weights.packed_cpu_experts[eid];
      scratch_moe_hidden_.resize(expert_hidden);
      if(!e.up.gemv(scratch_moe_latent_in_,scratch_moe_hidden_,scratch_wire_row_))return false;
      for(float& x:scratch_moe_hidden_)x=squared_relu_tanh_clamp16(x);
      if(!e.down.gemv(scratch_moe_hidden_,scratch_moe_expert_out_,scratch_wire_row_))return false;
    }else{
      std::string_view codec = is_vram_hit ? weights.hot_expert_codec : weights.cold_expert_codec;
      if (codec.empty()) {
        codec = is_vram_hit ? weights.cold_expert_codec : weights.hot_expert_codec;
      }

      auto*& entry=is_vram_hit ? hot_entry : cold_entry;
      if (!entry) entry=dot_registry_.find(codec);
      if (!entry || !cpu::run_bottleneck_expert_ffn_resolved(*entry,
                                        weights.routed_experts[eid],
                                        scratch_moe_latent_in_.data(),
                                        scratch_moe_expert_out_.data(),
                                        bdims,
                                        &scratch_moe_hidden_)) {
        return false;
      }
    }
    for (uint32_t i = 0U; i < latent_dim; ++i) {
      scratch_moe_latent_accum_[i] =
          sanitize_f32(scratch_moe_latent_accum_[i] + route_w * expert_out[i]);
    }
  }

  // Stage 4: Up-project routed bottleneck sum back to [dim]
  const bool direct_output=!has_shared && !(weights.apply_shortcut_moe_pos1 && weights.shortcut_residual);
  if(!lu.project(scratch_moe_latent_accum_.data(),direct_output?y_out:scratch_moe_routed_out_.data(),
                 scratch_wire_row_))return false;

  // Stage 5: Shared expert. Resolve its independent physical formats.
  // The up projection now checks the common activation once instead of
  // repeating finite checks for every row.
  if(has_shared) {
    scratch_moe_shared_hidden_.resize(sh_hidden);
    if(!su.project(x_in,scratch_moe_shared_hidden_.data(),scratch_wire_row_))return false;
    for(float& x:scratch_moe_shared_hidden_)x=squared_relu_tanh_clamp16(x);
    scratch_moe_shared_out_.resize(dim);
    if(!sd.project(scratch_moe_shared_hidden_.data(),scratch_moe_shared_out_.data(),scratch_wire_row_))return false;
  }

  // Stage 6: Combine Routed + Shared + Shortcut-MoE (shortcut_moe_pos1)
  if(!direct_output)for (uint32_t i = 0U; i < dim; ++i) {
    float val = scratch_moe_routed_out_[i];
    if (has_shared) {
      val += scratch_moe_shared_out_[i];
    }
    if (weights.apply_shortcut_moe_pos1 && weights.shortcut_residual != nullptr) {
      val += sanitize_f32(weights.shortcut_residual[i]);
    }
    y_out[i] = sanitize_f32(val);
  }

  if (diag_out != nullptr) {
    diag_out->picks = picks;
    diag_out->num_picks = top_k;
    diag_out->vram_hits = vram_hits;
    diag_out->ram_hits = ram_hits;
  }
  return true;
}

bool CpuNemoChonkBackend::moe_512_top10_batch(uint32_t layer,std::span<const float> inputs,
                                   const MoeStepWeights& weights,std::span<const float> shortcuts,
                                   std::span<float> outputs) {
  if(!initialized_||layer>=dims_.num_moe_layers||inputs.empty()||inputs.size()%dims_.dim||
     outputs.size()!=inputs.size()||(!shortcuts.empty()&&shortcuts.size()!=inputs.size()))return false;
  const uint32_t dim=dims_.dim,latent=dims_.moe_expert_latent_dim,hidden=dims_.moe_expert_hidden_dim;
  const size_t n=inputs.size()/dim;
  const std::less<const void*> lt{};
  auto overlaps=[&](std::span<const float> s) {
    return !s.empty()&&lt(s.data(),outputs.data()+outputs.size())&&lt(outputs.data(),s.data()+s.size());
  };
  if(overlaps(inputs)||overlaps(shortcuts))return false;
  auto serial=[&](bool reuse_routes=false) {
    auto w=weights;
    for(size_t t=0;t<n;++t) {
      if(!shortcuts.empty())w.shortcut_residual=shortcuts.data()+t*dim;
      if(!moe_step_routed(layer,inputs.data()+t*dim,w,outputs.data()+t*dim,nullptr,
                          reuse_routes?&scratch_moe_batch_picks_[t]:nullptr))return false;
    }
    return true;
  };
  if(n==1||weights.packed_cpu_experts.empty())return serial();
  const uint32_t experts=weights.num_routed_experts?weights.num_routed_experts:dims_.moe_num_routed_experts;
  const uint32_t top_k=std::min<uint32_t>(dims_.moe_top_k,kMoeTopK);
  if(!top_k||experts<top_k||experts>kMoeNumRoutedExperts||weights.packed_cpu_experts.size()<experts||
     n>SIZE_MAX/experts||n>SIZE_MAX/top_k||n*top_k>SIZE_MAX/latent||n>SIZE_MAX/hidden)return false;
  const uint32_t sh_hidden=weights.shared_hidden_dim?weights.shared_hidden_dim:hidden;
  using PM=cpu::PackedGgufMoeWeights;
  const auto* pw=weights.packed_wire;
  const auto router=resolve_projection(weights.w_router,pw,&PM::router,experts,dim);
  const auto ld=resolve_projection(weights.w_latent_down,pw,&PM::latent_down,latent,dim);
  const auto lu=resolve_projection(weights.w_latent_up,pw,&PM::latent_up,dim,latent);
  const auto su=resolve_projection(weights.w_shared_up,pw,&PM::shared_up,sh_hidden,dim);
  const auto sd=resolve_projection(weights.w_shared_down,pw,&PM::shared_down,dim,sh_hidden);
  const bool has_shared=su.present()&&sd.present();
  if(!router.valid()||!ld.valid()||!lu.valid()||
     ((su.packed||sd.packed)&&su.present()!=sd.present())||(has_shared&&(!su.valid()||!sd.valid()))||
     (has_shared&&n>SIZE_MAX/sh_hidden)||
     !prepare_projection_scratch(scratch_wire_row_,{router,ld,lu,su,sd}))return false;
  try {
    scratch_moe_batch_[0].resize(n*experts);
    scratch_moe_batch_picks_.resize(n);
    scratch_moe_batch_routes_.clear();scratch_moe_batch_routes_.reserve(n*top_k);
    if(!router.project_batch(inputs,scratch_moe_batch_[0],scratch_wire_row_))return false;
    std::array<size_t,kMoeNumRoutedExperts+1> counts{};
    size_t unique=0,max_group=0;
    std::array<uint32_t,kMoeNumRoutedExperts> ids{};
    for(size_t t=0;t<n;++t) {
      auto& picks=scratch_moe_batch_picks_[t];
      picks=cpu_moe_route(scratch_moe_batch_[0].data()+t*experts,weights,experts,top_k);
      for(uint32_t p=0;p<top_k;++p) {
        const auto e=picks[p].expert_id;
        if(e>=experts)return false;
        if(sanitize_f32(picks[p].weight)==0.f)continue;
        if(!weights.packed_cpu_experts[e].compatible(latent,hidden))return false;
        if(counts[e+1]++==0)ids[unique++]=e;
        max_group=std::max(max_group,counts[e+1]);
      }
    }
    for(uint32_t e=0;e<experts;++e)counts[e+1]+=counts[e];
    const size_t active=counts[experts];
    // Disjoint routing gives scarce row reuse and can favor the existing
    // per-token parallel CPU pool. This is a dispatch choice, not admission.
    if(opts_.cpu_threads!=1&&active-unique<active/4)return serial(true);
    auto cursor=counts;
    scratch_moe_batch_routes_.resize(active);
    for(size_t t=0;t<n;++t)for(uint32_t p=0;p<top_k;++p) {
      const auto& pick=scratch_moe_batch_picks_[t][p];
      if(sanitize_f32(pick.weight)!=0.f)scratch_moe_batch_routes_[cursor[pick.expert_id]++]=t*top_k+p;
    }
    // Per-route latent result slots preserve exact token-local reduction
    // order independent of the expert-major execution order.
    if(max_group>SIZE_MAX/hidden)return false;
    scratch_moe_batch_[1].resize(n*latent);scratch_moe_batch_[2].resize(n*top_k*latent);
    if(has_shared) {
      scratch_moe_batch_[5].resize(n*sh_hidden);scratch_moe_batch_[6].resize(n*dim);
    }
    if(!ld.project_batch(inputs,scratch_moe_batch_[1],scratch_wire_row_))return false;
    auto run_group=[&](uint32_t e,std::vector<float>& latent_scratch,
                       std::vector<float>& hidden_scratch,std::vector<float>& wire_scratch) {
      const size_t first=counts[e],count=counts[e+1]-first;
      if(!count)return true;
      const auto& expert=weights.packed_cpu_experts[e];
      // Grouped routes are in increasing token/slot order. Contiguous input
      // rows and result slots can be handed directly to the projections.
      const auto routes=std::span<const size_t>(scratch_moe_batch_routes_).subspan(first,count);
      const size_t token0=routes.front()/top_k,slot0=routes.front();
      const bool direct_in=routes.back()/top_k-token0==count-1;
      const bool direct_out=routes.back()-slot0==count-1;
      auto hidden_tile=std::span<float>(hidden_scratch).first(count*hidden);
      std::span<const float> src;
      if(direct_in)src=std::span<const float>(scratch_moe_batch_[1]).subspan(token0*latent,count*latent);
      else {
        for(size_t i=0;i<count;++i)
          std::copy_n(scratch_moe_batch_[1].data()+(routes[i]/top_k)*latent,latent,latent_scratch.data()+i*latent);
        src=std::span<const float>(latent_scratch).first(count*latent);
      }
      if(!expert.up.gemv_batch(src,hidden_tile,wire_scratch))return false;
      for(float& x:hidden_tile)x=squared_relu_tanh_clamp16(x);
      auto dst=direct_out ? std::span<float>(scratch_moe_batch_[2]).subspan(slot0*latent,count*latent)
                          : std::span<float>(latent_scratch).first(count*latent);
      if(!expert.down.gemv_batch(hidden_tile,dst,wire_scratch))return false;
      if(!direct_out)for(size_t i=0;i<count;++i)
        std::copy_n(dst.data()+i*latent,latent,scratch_moe_batch_[2].data()+routes[i]*latent);
      return true;
    };
    bool parallel=false;
    const uint32_t wanted=std::min(top_k,opts_.cpu_threads?opts_.cpu_threads:
                                  std::max(1U,std::thread::hardware_concurrency()));
    if(unique>=2&&wanted>=2&&
       (opts_.cpu_threads||uint64_t(latent)*hidden>=(1ULL<<20)/std::max<size_t>(1,active))) {
      try {
        if(!packed_expert_pool_||packed_expert_pool_->num_threads()!=wanted) {
          auto pool=std::make_unique<strata::common::StaticThreadPool>(wanted);
          packed_worker_scratch_.resize(wanted);packed_expert_pool_=std::move(pool);
        }
        // Only nonempty groups are submitted; the same worker team handles
        // ordinary token experts and grouped prefill experts.
        const uint32_t jobs=static_cast<uint32_t>(unique);
        for(uint32_t w=0;w<std::min(wanted,jobs);++w) {
          auto& scratch=packed_worker_scratch_[w];
          scratch.latent.resize(max_group*latent);scratch.hidden.resize(max_group*hidden);
          if(scratch.row.size()<std::max(hidden,latent))scratch.row.resize(std::max(hidden,latent));
        }
        std::fenv_t env;
        if(std::fegetenv(&env)==0) {
          std::atomic<bool> ok{true};
          packed_expert_pool_->parallel_for_static_with_worker(jobs,[&](uint32_t worker,uint32_t begin,uint32_t end) {
            std::fenv_t previous;
            if(std::fegetenv(&previous)!=0||std::fesetenv(&env)!=0) {
              ok.store(false,std::memory_order_relaxed);return;
            }
            struct Restore {std::fenv_t previous;~Restore(){(void)std::fesetenv(&previous);}} restore{previous};
            auto& scratch=packed_worker_scratch_[worker];
            for(uint32_t j=begin;j<end;++j)
              if(!run_group(ids[j],scratch.latent,scratch.hidden,scratch.row)) {
                ok.store(false,std::memory_order_relaxed);return;
              }
          });
          parallel=ok.load(std::memory_order_relaxed);
        }
      }catch(const std::exception&){parallel=false;}
      if(parallel)++packed_parallel_dispatches_;
      else ++packed_parallel_fallbacks_;
    }
    if(!parallel) {
      // Worker failure can only affect scratch, so rerun the complete
      // groups on the same physical CPU path before reduction/publication.
      scratch_moe_batch_[3].resize(max_group*latent);scratch_moe_batch_[4].resize(max_group*hidden);
      for(size_t j=0;j<unique;++j)
        if(!run_group(ids[j],scratch_moe_batch_[3],scratch_moe_batch_[4],scratch_wire_row_))return false;
    }
    std::fill(scratch_moe_batch_[1].begin(),scratch_moe_batch_[1].end(),0.f);
    for(size_t t=0;t<n;++t)for(uint32_t p=0;p<top_k;++p) {
      const float weight=sanitize_f32(scratch_moe_batch_picks_[t][p].weight);
      if(weight==0.f)continue;
      const float* expert=scratch_moe_batch_[2].data()+(t*top_k+p)*latent;
      float* accum=scratch_moe_batch_[1].data()+t*latent;
      for(uint32_t i=0;i<latent;++i)accum[i]=sanitize_f32(accum[i]+weight*expert[i]);
    }
    // Ownership remains explicit CPU/RAM; count logical expert uses, not
    // pretend that repeated physical reads are independent VRAM hits.
    packed_cpu_expert_reads_+=n*top_k;
    if(!lu.project_batch(scratch_moe_batch_[1],outputs,scratch_wire_row_))return false;
    if(has_shared) {
      if(!su.project_batch(inputs,scratch_moe_batch_[5],scratch_wire_row_))return false;
      for(float& x:scratch_moe_batch_[5])x=squared_relu_tanh_clamp16(x);
      if(!sd.project_batch(scratch_moe_batch_[5],scratch_moe_batch_[6],scratch_wire_row_))return false;
    }
    if(!has_shared && !(weights.apply_shortcut_moe_pos1 && (!shortcuts.empty()||weights.shortcut_residual)))return true;
    for(size_t t=0;t<n;++t) {
      const float* shortcut=shortcuts.empty()?weights.shortcut_residual:shortcuts.data()+t*dim;
      for(uint32_t i=0;i<dim;++i) {
        float val=outputs[t*dim+i];
        if(has_shared)val+=scratch_moe_batch_[6][t*dim+i];
        if(weights.apply_shortcut_moe_pos1&&shortcut)val+=sanitize_f32(shortcut[i]);
        outputs[t*dim+i]=sanitize_f32(val);
      }
    }
    return true;
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
}

bool CpuNemoChonkBackend::dense_ffn_step(const float* x_in,
                                         const DenseFfnWeights& weights,
                                         float* y_out) {
  if (!initialized_ || !x_in || !y_out || (!weights.packed_wire && (!weights.w_up || !weights.w_down))) return false;
  const uint32_t dim = dims_.dim;
  const uint32_t hid = dims_.hidden_dim;
  scratch_dense_hidden_.resize(hid);

  if(weights.packed_wire) {
    const auto& w=*weights.packed_wire;
    if(!w.compatible(dim,hid) ||
       !w.up.gemv(std::span<const float>(x_in,dim),scratch_dense_hidden_,scratch_wire_row_))return false;
    if(w.gate&&w.up.same_storage(*w.gate)) {
      for(float& x:scratch_dense_hidden_)x=sanitize_f32(squared_relu_tanh_clamp16(x)*x);
    }else if(w.gate) {
      scratch_dense_gate_.resize(hid);
      if(!w.gate->gemv(std::span<const float>(x_in,dim),scratch_dense_gate_,scratch_wire_row_))return false;
      for(uint32_t i=0;i<hid;++i)
        scratch_dense_hidden_[i]=sanitize_f32(squared_relu_tanh_clamp16(scratch_dense_gate_[i])*scratch_dense_hidden_[i]);
    }else{
      for(float& x:scratch_dense_hidden_)x=squared_relu_tanh_clamp16(x);
    }
    return w.down.gemv(scratch_dense_hidden_,std::span<float>(y_out,dim),scratch_wire_row_);
  }

  const bool finite=std::all_of(x_in,x_in+dim,[](float x){return std::isfinite(x);});
  if (weights.w_gate==weights.w_up) {
    for(uint32_t j=0;j<hid;++j) {
      const float* up=weights.w_up+size_t(j)*dim;
      const float v=finite?dot_f32<true>(up,x_in,dim):dot_f32(up,x_in,dim);
      scratch_dense_hidden_[j]=sanitize_f32(squared_relu_tanh_clamp16(v)*v);
    }
  }else if (weights.w_gate != nullptr) {
    for(uint32_t j=0;j<hid;++j) {
      const float* up=weights.w_up+size_t(j)*dim;
      const float* gate=weights.w_gate+size_t(j)*dim;
      const auto [up_v,gate_v]=finite?paired_dot_f32<true>(up,gate,x_in,dim)
                                           :paired_dot_f32<false>(up,gate,x_in,dim);
      scratch_dense_hidden_[j]=sanitize_f32(squared_relu_tanh_clamp16(gate_v)*up_v);
    }
  } else {
    for(uint32_t j=0;j<hid;++j) {
      const float* up=weights.w_up+size_t(j)*dim;
      const float v=finite?dot_f32<true>(up,x_in,dim):dot_f32<false>(up,x_in,dim);
      scratch_dense_hidden_[j]=squared_relu_tanh_clamp16(v);
    }
  }

  gemv_f32(weights.w_down, scratch_dense_hidden_.data(), y_out, dim, hid);
  return true;
}

bool CpuNemoChonkBackend::dense_ffn_batch(std::span<const float> x,const DenseFfnWeights& weights,
                                          std::span<float> y) {
  if(!initialized_||x.empty()||x.size()%dims_.dim||x.size()!=y.size())return false;
  const size_t n=x.size()/dims_.dim;
  if(n==1)return dense_ffn_step(x.data(),weights,y.data());
  const std::less<const void*> lt{};
  if(lt(x.data(),y.data()+y.size())&&lt(y.data(),x.data()+x.size()))return false;
  const uint32_t dim=dims_.dim,hid=dims_.hidden_dim;
  const auto* w=weights.packed_wire;
  if(!w) {
    // Preserve the legacy dense path's exact intermediate signed zeros.
    for(size_t t=0;t<n;++t)
      if(!dense_ffn_step(x.data()+t*dim,weights,y.data()+t*dim))return false;
    return true;
  }
  if(!w->compatible(dim,hid))return false;
  const CpuProjection up{weights.w_up,w?&w->up:nullptr,hid,dim},
                      down{weights.w_down,w?&w->down:nullptr,dim,hid},
                      gate{w?nullptr:weights.w_gate,w&&w->gate?&*w->gate:nullptr,hid,dim};
  if(!up.valid()||!down.valid()||n>SIZE_MAX/hid)return false;
  const bool tied=w->gate&&w->up.same_storage(*w->gate);
  try {
    scratch_dense_hidden_batch_.resize(n*hid);
    if(gate.present()&&!tied)scratch_dense_gate_batch_.resize(n*hid);
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  if(!up.project_batch(x,scratch_dense_hidden_batch_,scratch_wire_row_))return false;
  if(tied) {
    for(float& v:scratch_dense_hidden_batch_)v=sanitize_f32(squared_relu_tanh_clamp16(v)*v);
  }else if(gate.present()) {
    if(!gate.project_batch(x,scratch_dense_gate_batch_,scratch_wire_row_))return false;
    for(size_t i=0;i<scratch_dense_hidden_batch_.size();++i)
      scratch_dense_hidden_batch_[i]=sanitize_f32(squared_relu_tanh_clamp16(scratch_dense_gate_batch_[i])*
                                                scratch_dense_hidden_batch_[i]);
  }else for(float& v:scratch_dense_hidden_batch_)v=squared_relu_tanh_clamp16(v);
  return down.project_batch(scratch_dense_hidden_batch_,y,scratch_wire_row_);
}

bool CpuNemoChonkBackend::lm_head_logits_packed(std::span<const float> hidden_in,
                                               const cpu::PackedGgufCpuMatrixView& weight,
                                               std::span<const float> bias,
                                               std::span<float> logits_out) {
  if(!initialized_ || hidden_in.size()!=dims_.dim ||
     (!bias.empty() && bias.size()!=logits_out.size()))return false;
  if(!bias.empty()) {
    const std::less<const void*> lt{};
    if(lt(bias.data(),logits_out.data()+logits_out.size()) &&
       lt(logits_out.data(),bias.data()+bias.size())) return false;
  }
  if(!weight.gemv(hidden_in,logits_out,scratch_wire_row_))return false;
  if(!bias.empty())for(size_t i=0;i<logits_out.size();++i)
    logits_out[i]=sanitize_f32(logits_out[i]+sanitize_f32(bias[i]));
  return true;
}

bool CpuNemoChonkBackend::lm_head_logits_packed_batch(
    std::span<const float> hidden_tokens,const cpu::PackedGgufCpuMatrixView& weight,
    std::span<const float> bias,std::span<float> logits_tokens) {
  if(!initialized_||weight.cols()!=dims_.dim||(!bias.empty()&&bias.size()!=weight.rows()))return false;
  if(!bias.empty()&&!logits_tokens.empty()) {
    const std::less<const void*> lt{};
    if(lt(bias.data(),logits_tokens.data()+logits_tokens.size())&&
       lt(logits_tokens.data(),bias.data()+bias.size()))return false;
  }
  if(!weight.gemv_batch(hidden_tokens,logits_tokens,scratch_wire_row_))return false;
  if(!bias.empty())for(size_t base=0;base<logits_tokens.size();base+=bias.size())
    for(size_t i=0;i<bias.size();++i)
      logits_tokens[base+i]=sanitize_f32(logits_tokens[base+i]+sanitize_f32(bias[i]));
  return true;
}

bool CpuNemoChonkBackend::wide_residual_mix(float* streams_flat,
                                            uint32_t num_streams,
                                            const float* sublayer_out,
                                            const float* mix_matrix,
                                            const float* inject_weights,
                                            uint32_t dim) {
  if (!streams_flat || !sublayer_out || num_streams == 0U || dim == 0U) return false;

  if(num_streams>std::numeric_limits<size_t>::max()/sizeof(float)/dim||
     num_streams>std::numeric_limits<size_t>::max()/sizeof(float)/num_streams)return false;
  const size_t total=size_t(num_streams)*dim;
  const size_t coeffs=size_t(num_streams)*num_streams;
  const std::less<const void*> lt{};
  const bool update_alias=lt(streams_flat,sublayer_out+dim)&&lt(sublayer_out,streams_flat+total);
  try {
    if(num_streams!=3)scratch_wide_inputs_.resize(num_streams);
    scratch_wide_inject_.resize(num_streams);
    scratch_wide_coeffs_.resize(coeffs);
    if(update_alias)scratch_wide_update_.assign(sublayer_out,sublayer_out+dim);
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  const float* update=update_alias?scratch_wide_update_.data():sublayer_out;
  const float retention=std::isfinite(dims_.wide_residual_retention_init)
      ? dims_.wide_residual_retention_init : kWideResidualRetentionInit;
  const float off_diag=num_streams>1?((1.0f-retention)/float(num_streams-1)):0.0f;
  // Copy coefficients once (even if caller aliases them with streams),
  // then read each source column into tiny scratch before writing in place.
  for(uint32_t s=0;s<num_streams;++s) {
    scratch_wide_inject_[s]=inject_weights?sanitize_f32(inject_weights[s]):(s==0?1.0f:0.0f);
    for(uint32_t k=0;k<num_streams;++k)
      scratch_wide_coeffs_[size_t(s)*num_streams+k]=mix_matrix?
          sanitize_f32(mix_matrix[size_t(s)*num_streams+k]):(s==k?retention:off_diag);
  }
  if(num_streams==3) {
    // Three physical streams: read the three inputs once per column into
    // registers before overwriting any. Preserve reference FP64 add order.
    const auto* c=scratch_wide_coeffs_.data();
    const auto* inj=scratch_wide_inject_.data();
    for(uint32_t d=0;d<dim;++d) {
      const double x=sanitize_f32(streams_flat[d]),y=sanitize_f32(streams_flat[size_t(dim)+d]),
                   z=sanitize_f32(streams_flat[2*size_t(dim)+d]),u=sanitize_f32(update[d]);
      for(size_t j=0;j<3;++j) {
        double acc=double(inj[j])*u;
        acc+=double(c[3*j])*x;acc+=double(c[3*j+1])*y;acc+=double(c[3*j+2])*z;
        streams_flat[j*dim+d]=std::isfinite(acc)?static_cast<float>(acc):0.f;
      }
    }
    return true;
  }
  for(uint32_t d=0;d<dim;++d) {
    const double u=static_cast<double>(sanitize_f32(update[d]));
    for(uint32_t k=0;k<num_streams;++k)scratch_wide_inputs_[k]=sanitize_f32(streams_flat[size_t(k)*dim+d]);
    for(uint32_t s=0;s<num_streams;++s) {
      double acc=static_cast<double>(scratch_wide_inject_[s])*u;
      for(uint32_t k=0;k<num_streams;++k)
        acc+=static_cast<double>(scratch_wide_coeffs_[size_t(s)*num_streams+k])*static_cast<double>(scratch_wide_inputs_[k]);
      streams_flat[size_t(s)*dim+d]=std::isfinite(acc)?static_cast<float>(acc):0.0f;
    }
  }

  return true;
}

bool CpuNemoChonkBackend::lm_head_logits(const float* hidden_in,
                                         const float* lm_head_weight,
                                         const float* lm_head_bias,
                                         float* logits_out,
                                         uint32_t vocab_size) {
  if (!initialized_ || !hidden_in || !lm_head_weight || !logits_out) return false;
  const uint32_t eff_vocab = (vocab_size != 0U) ? vocab_size : dims_.vocab_size;
  if (eff_vocab == 0U) return false;
  std::less<const void*> ptr_lt{};
  if (ptr_lt(hidden_in, logits_out + eff_vocab) && ptr_lt(logits_out, hidden_in + dims_.dim)) {
    return false;
  }
  gemv_f32(lm_head_weight, hidden_in, logits_out, eff_vocab, dims_.dim, lm_head_bias);
  return true;
}

bool CpuNemoChonkBackend::snapshot_state(NemoChonkStateSnapshot& out) const {
  if (!initialized_) return false;
  out.valid = false;
  out.fp8_dsa_kv=opts_.fp8_dsa_kv;
  out.seq_len = seq_len_;
  out.state_epoch = state_epoch_;

  out.gdp_conv_states.resize(gdp_states_.size());
  out.gdp_recurrent_states.resize(gdp_states_.size());
  for (size_t l = 0U; l < gdp_states_.size(); ++l) {
    out.gdp_conv_states[l] = gdp_states_[l].conv_state;
    out.gdp_recurrent_states[l] = gdp_states_[l].recurrent_state;
  }

  const size_t n_dsa = dsa_kv_.size();
  out.dsa_layer_seq_lens.resize(n_dsa);
  auto set_size=[n_dsa](auto& v,bool active){ if(active)v.resize(n_dsa);else v.clear(); };
  const bool fp8=out.fp8_dsa_kv;
  set_size(out.dsa_k_fp8,fp8);set_size(out.dsa_v_fp8,fp8);set_size(out.dsa_idx_k_fp8,fp8);
  set_size(out.dsa_k_scales,fp8);set_size(out.dsa_v_scales,fp8);set_size(out.dsa_idx_k_scales,fp8);
  set_size(out.dsa_k_f32,!fp8);set_size(out.dsa_v_f32,!fp8);set_size(out.dsa_idx_k_f32,!fp8);
  auto prefix=[](auto& dst,const auto& src,size_t n){
    dst.assign(src.begin(),src.begin()+static_cast<std::ptrdiff_t>(n));
  };
  for(size_t l=0;l<n_dsa;++l) {
    const auto& c=dsa_kv_[l];
    const uint32_t len=c.seq_len;
    out.dsa_layer_seq_lens[l]=len;
    const size_t kv=size_t(len)*dims_.dsa_head_dim, idx=size_t(len)*dims_.dsa_indexer_head_dim;
    if(fp8) {
      prefix(out.dsa_k_fp8[l],c.k_fp8,kv);prefix(out.dsa_v_fp8[l],c.v_fp8,kv);
      prefix(out.dsa_idx_k_fp8[l],c.idx_k_fp8,idx);
      prefix(out.dsa_k_scales[l],c.k_scales,len);prefix(out.dsa_v_scales[l],c.v_scales,len);
      prefix(out.dsa_idx_k_scales[l],c.idx_k_scales,len);
    }else{
      prefix(out.dsa_k_f32[l],c.k_f32,kv);prefix(out.dsa_v_f32[l],c.v_f32,kv);
      prefix(out.dsa_idx_k_f32[l],c.idx_k_f32,idx);
    }
  }

  out.valid = true;
  return true;
}

bool CpuNemoChonkBackend::restore_state(const NemoChonkStateSnapshot& snap) {
  if (!initialized_ || !snap.valid || opts_.fp8_dsa_kv!=snap.fp8_dsa_kv || snap.seq_len>max_ctx_)return false;
  const size_t n_dsa=dsa_kv_.size();
  const bool fp8=snap.fp8_dsa_kv;
  if(snap.gdp_conv_states.size()!=gdp_states_.size() || snap.gdp_recurrent_states.size()!=gdp_states_.size() ||
     snap.dsa_layer_seq_lens.size()!=n_dsa)return false;
  auto layer_count=[n_dsa](const auto& v,bool active){return v.size()==(active?n_dsa:0U);};
  if(!layer_count(snap.dsa_k_fp8,fp8)||!layer_count(snap.dsa_v_fp8,fp8)||!layer_count(snap.dsa_idx_k_fp8,fp8)||
     !layer_count(snap.dsa_k_scales,fp8)||!layer_count(snap.dsa_v_scales,fp8)||!layer_count(snap.dsa_idx_k_scales,fp8)||
     !layer_count(snap.dsa_k_f32,!fp8)||!layer_count(snap.dsa_v_f32,!fp8)||!layer_count(snap.dsa_idx_k_f32,!fp8))return false;
  uint32_t max_len=0;
  for(uint32_t len:snap.dsa_layer_seq_lens)max_len=std::max(max_len,len);
  if(max_len!=snap.seq_len)return false;

  // Validate dimensions before mutating state
  for (size_t l = 0U; l < gdp_states_.size(); ++l) {
    if (snap.gdp_conv_states[l].size() != gdp_states_[l].conv_state.size() ||
        snap.gdp_recurrent_states[l].size() != gdp_states_[l].recurrent_state.size()) {
      return false;
    }
  }
  for (size_t l = 0U; l < dsa_kv_.size(); ++l) {
    const uint32_t len = snap.dsa_layer_seq_lens[l];
    if (len > max_ctx_) return false;
    const size_t kv_bytes = static_cast<size_t>(len) * dims_.dsa_head_dim;
    const size_t idx_bytes = static_cast<size_t>(len) * dims_.dsa_indexer_head_dim;
    if(fp8) {
      if(snap.dsa_k_fp8[l].size()!=kv_bytes||snap.dsa_v_fp8[l].size()!=kv_bytes||
         snap.dsa_idx_k_fp8[l].size()!=idx_bytes||snap.dsa_k_scales[l].size()!=len||
         snap.dsa_v_scales[l].size()!=len||snap.dsa_idx_k_scales[l].size()!=len)return false;
    } else if(snap.dsa_k_f32[l].size()!=kv_bytes||snap.dsa_v_f32[l].size()!=kv_bytes||
              snap.dsa_idx_k_f32[l].size()!=idx_bytes)return false;
  }

  // Allocate per-layer backing before publishing any restored state.
  for (size_t l=0;l<dsa_kv_.size();++l)
    if (!ensure_dsa_rows(dsa_kv_[l],snap.dsa_layer_seq_lens[l])) return false;

  // Commit bit-exact restore. A full restore supersedes an append mark.
  append_checkpoint_active_=false;
  seq_len_ = snap.seq_len;
  state_epoch_ = snap.state_epoch;
  for (size_t l = 0U; l < gdp_states_.size(); ++l) {
    std::memcpy(gdp_states_[l].conv_state.data(), snap.gdp_conv_states[l].data(),
                snap.gdp_conv_states[l].size() * sizeof(float));
    std::memcpy(gdp_states_[l].recurrent_state.data(), snap.gdp_recurrent_states[l].data(),
                snap.gdp_recurrent_states[l].size() * sizeof(float));
  }

  auto copy_prefix=[](auto& dst,const auto& src){
    if(!src.empty())std::copy(src.begin(),src.end(),dst.begin());
  };
  for(size_t l=0;l<n_dsa;++l) {
    auto& c=dsa_kv_[l];
    if(fp8) {
      copy_prefix(c.k_fp8,snap.dsa_k_fp8[l]);copy_prefix(c.v_fp8,snap.dsa_v_fp8[l]);
      copy_prefix(c.idx_k_fp8,snap.dsa_idx_k_fp8[l]);
      copy_prefix(c.k_scales,snap.dsa_k_scales[l]);copy_prefix(c.v_scales,snap.dsa_v_scales[l]);
      copy_prefix(c.idx_k_scales,snap.dsa_idx_k_scales[l]);
    }else{
      copy_prefix(c.k_f32,snap.dsa_k_f32[l]);copy_prefix(c.v_f32,snap.dsa_v_f32[l]);
      copy_prefix(c.idx_k_f32,snap.dsa_idx_k_f32[l]);
      const auto finite=[](const auto& v){return std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);});};
      c.k_f32_finite=finite(snap.dsa_k_f32[l]);
      c.v_f32_finite=finite(snap.dsa_v_f32[l]);
      c.idx_f32_finite=finite(snap.dsa_idx_k_f32[l]);
    }
    // Suffix bytes are unreachable and are overwritten on a later append.
    c.seq_len=snap.dsa_layer_seq_lens[l];
  }

  return true;
}

bool CpuNemoChonkBackend::preserve_gdp_layer(uint32_t l) {
  if(!append_checkpoint_active_||append_saved_mask_[l])return true;
  try {
    append_saved_gdp_[l]=gdp_states_[l];
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  append_saved_mask_[l]=1;
  return true;
}

bool CpuNemoChonkBackend::begin_append_checkpoint() {
  if(!initialized_||append_checkpoint_active_)return false;
  try {
    append_saved_gdp_.resize(gdp_states_.size());
    append_saved_mask_.assign(gdp_states_.size(),0);
    append_saved_lengths_.resize(dsa_kv_.size());
    for(size_t l=0;l<dsa_kv_.size();++l)append_saved_lengths_[l]=dsa_kv_[l].seq_len;
  }catch(const std::bad_alloc&){return false;}
   catch(const std::length_error&){return false;}
  append_saved_seq_len_=seq_len_;
  append_saved_epoch_=state_epoch_;
  append_checkpoint_active_=true;
  return true;
}

bool CpuNemoChonkBackend::rollback_append_checkpoint() {
  if(!initialized_||!append_checkpoint_active_)return false;
  // No old row can have been overwritten while the mark was active.
  // Preserve all accepted KV bytes, trim only unpublished suffix lengths.
  for(size_t l=0;l<gdp_states_.size();++l)
    if(append_saved_mask_[l]) std::swap(gdp_states_[l],append_saved_gdp_[l]);
  for(size_t l=0;l<dsa_kv_.size();++l)dsa_kv_[l].seq_len=append_saved_lengths_[l];
  seq_len_=append_saved_seq_len_;
  state_epoch_=append_saved_epoch_;
  append_checkpoint_active_=false;
  return true;
}

bool CpuNemoChonkBackend::commit_append_checkpoint() {
  if(!initialized_||!append_checkpoint_active_)return false;
  append_checkpoint_active_=false;
  return true;
}

bool CpuNemoChonkBackend::release_append_checkpoint_storage() noexcept {
  if(append_checkpoint_active_)return false;
  decltype(append_saved_gdp_){}.swap(append_saved_gdp_);
  decltype(append_saved_mask_){}.swap(append_saved_mask_);
  decltype(append_saved_lengths_){}.swap(append_saved_lengths_);
  return true;
}

std::unique_ptr<INemoChonkBackend> make_cpu_backend() {
  return std::make_unique<CpuNemoChonkBackend>();
}

} // namespace strata::nemochonk
