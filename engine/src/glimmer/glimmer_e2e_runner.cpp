// ============================================================================
// Muse Glimmer 1.5 30B — Real-GGUF End-to-End RX 7800 XT (gfx1101) GPU Runner
// ============================================================================

#include "glimmer_e2e_runner.hpp"
#include "glimmer_config.hpp"
#include "glimmer_quant_dequant.hpp"
#include "glimmer_tokenizer.hpp"
#include "hip/glimmer_e2e_gfx1101.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::e2e {

#ifdef STRATA_ENABLE_HIP

namespace {

struct GgufTensorEntry {
  std::string name;
  uint32_t n_dims = 0;
  uint64_t dims[4] = {};
  uint32_t qtype = 0;
  uint64_t offset = 0;
  uint64_t n_bytes = 0;
};

struct GgufParsedFile {
  void* mmap_base = nullptr;
  size_t file_size = 0;
  uint64_t data_offset = 0;
  std::unordered_map<std::string, GgufTensorEntry> tensors;
  std::unordered_map<std::string, float> kv_f32;
  std::unordered_map<std::string, uint64_t> kv_u64;
  std::unordered_map<std::string, std::string> kv_str;

  ~GgufParsedFile() { close(); }
  GgufParsedFile() = default;
  GgufParsedFile(const GgufParsedFile&) = delete;
  GgufParsedFile& operator=(const GgufParsedFile&) = delete;

  void close() {
    if (mmap_base && mmap_base != MAP_FAILED) {
      munmap(mmap_base, file_size);
    }
    mmap_base = nullptr;
    file_size = 0;
    tensors.clear();
  }

  static uint64_t tensor_nbytes(uint32_t qtype, uint64_t n_elem) {
    switch (qtype) {
      case 0: return n_elem * 4ULL;              // F32
      case 1: return n_elem * 2ULL;              // F16
      case 8: return (n_elem / 32ULL) * 34ULL;   // Q8_0
      case 12: return (n_elem / 256ULL) * 144ULL;// Q4_K
      case 14: return (n_elem / 256ULL) * 210ULL;// Q6_K
      case 18: return (n_elem / 256ULL) * 98ULL; // IQ3_XXS
      case 21: return (n_elem / 256ULL) * 110ULL;// IQ3_S
      case 30: return n_elem * 2ULL;             // BF16
      default: return n_elem * 2ULL;
    }
  }

  bool open(const std::string& path, std::string& err) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open: " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_size < 24) {
      ::close(fd);
      err = "cannot stat: " + path;
      return false;
    }
    file_size = static_cast<size_t>(st.st_size);
    mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mmap_base == MAP_FAILED) {
      mmap_base = nullptr;
      err = "mmap failed: " + path;
      return false;
    }

    const auto* base = static_cast<const uint8_t*>(mmap_base);
    size_t pos = 0;
    auto rd = [&](void* dst, size_t n) -> bool {
      if (pos + n > file_size) return false;
      std::memcpy(dst, base + pos, n);
      pos += n;
      return true;
    };
    auto rd_u32 = [&](uint32_t& v) { return rd(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return rd(&v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
      uint64_t len = 0;
      if (!rd_u64(len) || pos + len > file_size) return false;
      s.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
      return true;
    };
    auto skip_val = [&](uint32_t t, const std::string* key) -> bool {
      switch (t) {
        case 0: { uint8_t v; if (!rd(&v, 1)) return false; if (key) kv_u64[*key] = v; return true; }
        case 1: { int8_t v; if (!rd(&v, 1)) return false; return true; }
        case 2: { uint16_t v; if (!rd(&v, 2)) return false; if (key) kv_u64[*key] = v; return true; }
        case 3: { int16_t v; if (!rd(&v, 2)) return false; return true; }
        case 4: { uint32_t v; if (!rd(&v, 4)) return false; if (key) kv_u64[*key] = v; return true; }
        case 5: { int32_t v; if (!rd(&v, 4)) return false; if (key) kv_u64[*key] = static_cast<uint64_t>(v); return true; }
        case 6: { float v; if (!rd(&v, 4)) return false; if (key) kv_f32[*key] = v; return true; }
        case 7: { uint8_t v; if (!rd(&v, 1)) return false; if (key) kv_u64[*key] = v; return true; }
        case 8: { std::string s; if (!rd_str(s)) return false; if (key && s.size() < 256) kv_str[*key] = s; return true; }
        case 9: {
          uint32_t et = 0; uint64_t cnt = 0;
          if (!rd_u32(et) || !rd_u64(cnt)) return false;
          static constexpr size_t kSz[13] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
          if (et < 13 && kSz[et] > 0) {
            const size_t bytes = static_cast<size_t>(cnt) * kSz[et];
            if (pos + bytes > file_size) return false;
            pos += bytes;
            return true;
          }
          if (et == 8) {
            for (uint64_t i = 0; i < cnt; ++i) {
              uint64_t sl = 0;
              if (!rd_u64(sl) || pos + sl > file_size) return false;
              pos += static_cast<size_t>(sl);
            }
            return true;
          }
          return false;
        }
        case 10: { uint64_t v; if (!rd(&v, 8)) return false; if (key) kv_u64[*key] = v; return true; }
        case 11: { int64_t v; if (!rd(&v, 8)) return false; return true; }
        case 12: { double v; if (!rd(&v, 8)) return false; if (key) kv_f32[*key] = static_cast<float>(v); return true; }
        default: return false;
      }
    };

    char magic[4] = {};
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
        !rd_u32(ver) || !rd_u64(n_tensors) || !rd_u64(n_kv)) {
      err = "invalid GGUF header";
      return false;
    }
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
      std::string k;
      uint32_t t = 0;
      if (!rd_str(k) || !rd_u32(t) || !skip_val(t, &k)) {
        err = "failed reading GGUF KV";
        return false;
      }
      if (k == "general.alignment" && kv_u64.count(k)) alignment = kv_u64[k];
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorEntry e{};
      if (!rd_str(e.name) || !rd_u32(e.n_dims) || e.n_dims > 4) {
        err = "failed reading tensor header";
        return false;
      }
      uint64_t ne = 1;
      for (uint32_t d = 0; d < e.n_dims; ++d) {
        if (!rd_u64(e.dims[d])) return false;
        ne *= e.dims[d];
      }
      if (!rd_u32(e.qtype) || !rd_u64(e.offset)) return false;
      e.n_bytes = tensor_nbytes(e.qtype, ne);
      tensors.emplace(e.name, std::move(e));
    }
    data_offset = (static_cast<uint64_t>(pos) + alignment - 1ULL) / alignment * alignment;
    return true;
  }

  const uint8_t* tensor_host_ptr(const GgufTensorEntry& e) const {
    return static_cast<const uint8_t*>(mmap_base) + data_offset + e.offset;
  }
};

struct LayerDevicePtrs {
  const uint8_t* w_q = nullptr;
  const uint8_t* w_k = nullptr;
  const uint8_t* w_v = nullptr;
  const uint8_t* w_gate = nullptr;
  const uint8_t* w_o = nullptr;
  const uint8_t* w_ffn_gate = nullptr;
  const uint8_t* w_ffn_up = nullptr;
  const uint8_t* w_ffn_down = nullptr;
  const float* attn_norm = nullptr;
  const float* post_attn_norm = nullptr;
  const float* ffn_norm = nullptr;
  const float* post_ffw_norm = nullptr;
  const float* attn_q_norm = nullptr;
  const float* attn_k_norm = nullptr;
};

struct LoraPairDevice {
  const void* d_a = nullptr;
  const void* d_b = nullptr;
  int rank = 0;
  bool is_f16 = false;
  float scale = 1.0f;
};

struct LoadedLoraGpu {
  std::string path;
  float user_scale = 1.0f;
  float alpha = 1.0f;
  void* d_slab = nullptr;
  size_t slab_bytes = 0;
  LoraPairDevice tok_embd{};
  std::vector<std::array<LoraPairDevice, 8>> layers;

  ~LoadedLoraGpu() { release(); }
  void release() {
    if (d_slab) { (void)hipFree(d_slab); d_slab = nullptr; }
    slab_bytes = 0;
    layers.clear();
  }
};

class GlimmerE2EGpuRunner {
 public:
  GlimmerE2EGpuRunner() = default;
  ~GlimmerE2EGpuRunner() { release(); }

  bool load_model(const std::string& gguf_path, uint32_t max_ctx, std::string& err) {
    release();
    auto t0 = std::chrono::steady_clock::now();

    if (!gguf_.open(gguf_path, err)) return false;

    if (gguf_.kv_u64.count("muse-glimmer.block_count"))
      cfg_.num_layers = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.block_count"]);
    if (gguf_.kv_u64.count("muse-glimmer.embedding_length"))
      cfg_.hidden_size = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.embedding_length"]);
    if (gguf_.kv_u64.count("muse-glimmer.feed_forward_length"))
      cfg_.intermediate_size = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.feed_forward_length"]);
    if (gguf_.kv_u64.count("muse-glimmer.attention.head_count"))
      cfg_.num_q_heads = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.attention.head_count"]);
    if (gguf_.kv_u64.count("muse-glimmer.attention.head_count_kv"))
      cfg_.num_kv_heads = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.attention.head_count_kv"]);
    if (gguf_.kv_u64.count("muse-glimmer.attention.key_length"))
      cfg_.head_dim = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.attention.key_length"]);
    if (gguf_.kv_u64.count("muse-glimmer.vocab_size"))
      cfg_.vocab_size = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.vocab_size"]);
    if (gguf_.kv_u64.count("muse-glimmer.attention.sliding_window"))
      cfg_.swa_window = static_cast<uint32_t>(gguf_.kv_u64["muse-glimmer.attention.sliding_window"]);
    if (gguf_.kv_f32.count("muse-glimmer.rope.freq_base"))
      cfg_.rope_theta_local = gguf_.kv_f32["muse-glimmer.rope.freq_base"];
    if (gguf_.kv_f32.count("muse-glimmer.attention.layer_norm_rms_epsilon"))
      cfg_.pre_norm_eps = gguf_.kv_f32["muse-glimmer.attention.layer_norm_rms_epsilon"];
    if (gguf_.kv_f32.count("muse-glimmer.logit_scale"))
      cfg_.output_multiplier = gguf_.kv_f32["muse-glimmer.logit_scale"];
    if (gguf_.kv_f32.count("muse-glimmer.final_logit_softcapping"))
      cfg_.final_logit_softcap = gguf_.kv_f32["muse-glimmer.final_logit_softcapping"];

    max_ctx_ = std::max<uint32_t>(max_ctx, cfg_.swa_window);

    // Load embedded BPE tokenizer from GGUF (allow large chat_template & 439,802 merges)
    std::string tok_err;
    tokenizer::TokenizerLimits tok_lim{};
    tok_lim.max_merges = 1000000U;
    tok_lim.max_merge_bytes = 256U * 1024U;
    tok_lim.max_total_kv_bytes = 256ULL * 1024ULL * 1024ULL;
    tokenizer_loaded_ = tokenizer_.load_from_gguf_file(gguf_path, tok_lim, &tok_err);
    if (!tokenizer_loaded_) {
      std::fprintf(stderr, "[WARN] tokenizer load failed: %s\n", tok_err.c_str());
    }

    if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess) {
      err = "hipStreamCreateWithFlags failed";
      return false;
    }

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    layout.reserve(gguf_.tensors.size());
    for (const auto& [name, e] : gguf_.tensors) {
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      layout.emplace_back(name, total_bytes);
      total_bytes += e.n_bytes;
    }

    if (hipMalloc(&d_weights_slab_, total_bytes) != hipSuccess) {
      err = "hipMalloc failed for weights slab";
      return false;
    }
    weights_slab_bytes_ = total_bytes;

    std::unordered_map<std::string, uint8_t*> dev_ptrs;
    dev_ptrs.reserve(layout.size());
    auto* slab_u8 = static_cast<uint8_t*>(d_weights_slab_);
    for (const auto& [name, off] : layout) {
      const auto& e = gguf_.tensors.at(name);
      uint8_t* dst = slab_u8 + off;
      if (hipMemcpy(dst, gguf_.tensor_host_ptr(e), e.n_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        err = "hipMemcpy failed for tensor: " + name;
        return false;
      }
      dev_ptrs.emplace(name, dst);
    }

    auto get_u8 = [&](const std::string& n) -> const uint8_t* {
      auto it = dev_ptrs.find(n);
      return (it != dev_ptrs.end()) ? it->second : nullptr;
    };
    auto get_f32 = [&](const std::string& n) -> const float* {
      auto it = dev_ptrs.find(n);
      return (it != dev_ptrs.end()) ? reinterpret_cast<const float*>(it->second) : nullptr;
    };

    d_tok_embd_ = get_u8("token_embd.weight");
    d_output_norm_ = get_f32("output_norm.weight");
    d_lm_head_ = get_u8("output.weight");
    if (!d_tok_embd_ || !d_output_norm_ || !d_lm_head_) {
      err = "missing core embedding/output tensors";
      return false;
    }

    layers_.resize(cfg_.num_layers);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      auto& lw = layers_[l];
      lw.w_q = get_u8(p + "attn_q.weight");
      lw.w_k = get_u8(p + "attn_k.weight");
      lw.w_v = get_u8(p + "attn_v.weight");
      lw.w_gate = get_u8(p + "attn_gate.weight");
      lw.w_o = get_u8(p + "attn_output.weight");
      lw.w_ffn_gate = get_u8(p + "ffn_gate.weight");
      lw.w_ffn_up = get_u8(p + "ffn_up.weight");
      lw.w_ffn_down = get_u8(p + "ffn_down.weight");
      lw.attn_norm = get_f32(p + "attn_norm.weight");
      lw.post_attn_norm = get_f32(p + "post_attention_norm.weight");
      lw.ffn_norm = get_f32(p + "ffn_norm.weight");
      lw.post_ffw_norm = get_f32(p + "post_ffw_norm.weight");
      lw.attn_q_norm = get_f32(p + "attn_q_norm.weight");
      lw.attn_k_norm = get_f32(p + "attn_k_norm.weight");
      if (!lw.w_q || !lw.w_k || !lw.w_v || !lw.w_gate || !lw.w_o ||
          !lw.w_ffn_gate || !lw.w_ffn_up || !lw.w_ffn_down ||
          !lw.attn_norm || !lw.post_attn_norm || !lw.ffn_norm || !lw.post_ffw_norm ||
          !lw.attn_q_norm || !lw.attn_k_norm) {
        err = "missing tensor in layer " + std::to_string(l);
        return false;
      }
    }

    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t swa_layer_elems = static_cast<size_t>(cfg_.swa_window) * kv_dim;
    const size_t glob_layer_elems = static_cast<size_t>(max_ctx_) * kv_dim;
    const size_t total_kv_elems =
        (static_cast<size_t>(GlimmerConfig::kNumSwaLayers) * swa_layer_elems +
         static_cast<size_t>(GlimmerConfig::kNumGlobalLayers) * glob_layer_elems) * 2ULL;
    kv_slab_bytes_ = total_kv_elems * sizeof(uint16_t);
    if (hipMalloc(&d_kv_slab_, kv_slab_bytes_) != hipSuccess) {
      err = "hipMalloc failed for KV cache";
      return false;
    }
    (void)hipMemset(d_kv_slab_, 0, kv_slab_bytes_);

    d_k_caches_.resize(cfg_.num_layers);
    d_v_caches_.resize(cfg_.num_layers);
    size_t kv_off = 0;
    auto* kv_u16 = static_cast<uint16_t*>(d_kv_slab_);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const size_t layer_elems = GlimmerConfig::is_global_layer(l) ? glob_layer_elems : swa_layer_elems;
      d_k_caches_[l] = kv_u16 + kv_off; kv_off += layer_elems;
      d_v_caches_[l] = kv_u16 + kv_off; kv_off += layer_elems;
    }

    const size_t H = cfg_.hidden_size;
    const size_t Q = static_cast<size_t>(cfg_.num_q_heads) * cfg_.head_dim;
    const size_t KV = kv_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t V = cfg_.vocab_size;

    auto alloc_f32 = [&](float*& ptr, size_t n) -> bool {
      return hipMalloc(&ptr, n * sizeof(float)) == hipSuccess;
    };
    if (!alloc_f32(d_x_, H) || !alloc_f32(d_norm_, H) || !alloc_f32(d_q_, Q) ||
        !alloc_f32(d_k_, KV) || !alloc_f32(d_v_, KV) || !alloc_f32(d_gate_, Q) ||
        !alloc_f32(d_attn_out_, Q) || !alloc_f32(d_proj_out_, H) ||
        !alloc_f32(d_ffn_gate_, I) || !alloc_f32(d_ffn_up_, I) ||
        !alloc_f32(d_logits_, V) || !alloc_f32(d_lora_tmp_, 128) ||
        hipMalloc(&d_xq8_, (std::max(H, I) / 32ULL) * 36ULL) != hipSuccess ||
        hipMalloc(&d_xq8_out_, (std::max(H, I) / 32ULL) * 36ULL) != hipSuccess ||
        hipMalloc(&d_xf16_, std::max(H, I) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_step_state_, sizeof(e2e_hip::StepStateDev)) != hipSuccess ||
        hipMalloc(&d_argmax_id_, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_argmax_val_, sizeof(float)) != hipSuccess) {
      err = "hipMalloc failed for activation scratch";
      return false;
    }

    const char* q8_env = std::getenv("STRATA_GLIMMER_Q8_1");
    use_q8_1_ = (q8_env == nullptr || q8_env[0] != '0');
    const char* fdot2_env = std::getenv("STRATA_GLIMMER_FDOT2");
    use_fdot2_ = (fdot2_env != nullptr && fdot2_env[0] == '1');
    const char* graph_env = std::getenv("STRATA_GLIMMER_HIP_GRAPH");
    use_hip_graph_ = (graph_env == nullptr || graph_env[0] != '0');

    auto t1 = std::chrono::steady_clock::now();
    load_time_s_ = std::chrono::duration<double>(t1 - t0).count();
    return true;
  }

  bool attach_lora(const std::string& lora_path, float user_scale, std::string& err) {
    GgufParsedFile lf;
    if (!lf.open(lora_path, err)) return false;

    auto adapter = std::make_unique<LoadedLoraGpu>();
    adapter->path = lora_path;
    adapter->user_scale = user_scale;
    if (lf.kv_f32.count("adapter.lora.alpha")) adapter->alpha = lf.kv_f32["adapter.lora.alpha"];
    else if (lf.kv_f32.count("adapter.lora_alpha")) adapter->alpha = lf.kv_f32["adapter.lora_alpha"];
    else adapter->alpha = 1.0f;

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    for (const auto& [name, e] : lf.tensors) {
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      layout.emplace_back(name, total_bytes);
      total_bytes += e.n_bytes;
    }
    if (hipMalloc(&adapter->d_slab, total_bytes) != hipSuccess) {
      err = "hipMalloc failed for LoRA: " + lora_path;
      return false;
    }
    adapter->slab_bytes = total_bytes;

    std::unordered_map<std::string, std::pair<const void*, const GgufTensorEntry*>> dev_map;
    auto* slab_u8 = static_cast<uint8_t*>(adapter->d_slab);
    for (const auto& [name, off] : layout) {
      const auto& e = lf.tensors.at(name);
      uint8_t* dst = slab_u8 + off;
      if (hipMemcpy(dst, lf.tensor_host_ptr(e), e.n_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        err = "hipMemcpy failed for LoRA tensor: " + name;
        return false;
      }
      dev_map.emplace(name, std::make_pair(dst, &e));
    }

    auto bind_pair = [&](const std::string& base, LoraPairDevice& dst_pair) {
      auto ita = dev_map.find(base + ".lora_a");
      auto itb = dev_map.find(base + ".lora_b");
      if (ita == dev_map.end() || itb == dev_map.end()) return;
      const auto* ea = ita->second.second;
      int rank = static_cast<int>(std::min(ea->dims[0], ea->dims[1]));
      if (rank <= 0) rank = 1;
      dst_pair.d_a = ita->second.first;
      dst_pair.d_b = itb->second.first;
      dst_pair.rank = rank;
      dst_pair.is_f16 = (ea->qtype == 1);
      dst_pair.scale = user_scale * (adapter->alpha / static_cast<float>(rank));
    };

    bind_pair("token_embd.weight", adapter->tok_embd);
    adapter->layers.resize(cfg_.num_layers);
    static constexpr const char* kSuffix[8] = {
      "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
      "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      for (int s = 0; s < 8; ++s) {
        bind_pair(p + kSuffix[s], adapter->layers[l][s]);
      }
    }

    loras_.push_back(std::move(adapter));
    return true;
  }

  void apply_lora_proj(uint32_t l, int slot, const float* d_x, float* d_y, int in_dim, int out_dim) {
    for (const auto& lora : loras_) {
      const auto& p = lora->layers[l][slot];
      if (!p.d_a || !p.d_b || p.rank <= 0) continue;
      if (p.is_f16) {
        e2e_hip::launch_lora_add_f16(
            static_cast<const uint16_t*>(p.d_a), static_cast<const uint16_t*>(p.d_b),
            d_x, d_lora_tmp_, d_y, in_dim, out_dim, p.rank, p.scale, stream_);
      } else {
        e2e_hip::launch_lora_add_f32(
            static_cast<const float*>(p.d_a), static_cast<const float*>(p.d_b),
            d_x, d_lora_tmp_, d_y, in_dim, out_dim, p.rank, p.scale, stream_);
      }
    }
  }

  bool has_ffn_gate_up_lora(uint32_t l) const {
    for (const auto& lora : loras_) {
      if (lora->layers[l][5].d_a || lora->layers[l][6].d_a) return true;
    }
    return false;
  }

  int32_t forward_token(int32_t token_id, int pos, bool compute_logits) {
    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);
    const float eps = cfg_.pre_norm_eps;

    if (!(use_q8_1_ && use_hip_graph_ && compute_logits)) {
      e2e_hip::launch_embd_q4k(d_tok_embd_, token_id, d_x_, H, stream_);
      for (const auto& lora : loras_) {
        if (lora->tok_embd.d_a && lora->tok_embd.d_b && !lora->tok_embd.is_f16) {
          e2e_hip::launch_lora_embd_f32(
              static_cast<const float*>(lora->tok_embd.d_a),
              static_cast<const float*>(lora->tok_embd.d_b),
              token_id, lora->tok_embd.scale, d_x_, H, V, lora->tok_embd.rank, stream_);
        }
      }
      // Muse Glimmer 1.5 applies weightless RMSNorm immediately after token_embd!
      e2e_hip::launch_rmsnorm(d_x_, nullptr, d_x_, H, eps, stream_);
    }

    if (use_q8_1_) {
      auto emit_q8_1_body = [&](bool indirect) {
        if (indirect) {
          e2e_hip::launch_embd_q4k_indirect(d_tok_embd_, d_step_state_, d_x_, H, stream_);
          for (const auto& lora : loras_) {
            if (lora->tok_embd.d_a && lora->tok_embd.d_b && !lora->tok_embd.is_f16) {
              e2e_hip::launch_lora_embd_f32_indirect(
                  static_cast<const float*>(lora->tok_embd.d_a),
                  static_cast<const float*>(lora->tok_embd.d_b),
                  d_step_state_, lora->tok_embd.scale, d_x_, H, V, lora->tok_embd.rank, stream_);
            }
          }
          e2e_hip::launch_rmsnorm(d_x_, nullptr, d_x_, H, eps, stream_);
        }
        float* norm_f32_ptr = loras_.empty() ? nullptr : d_norm_;
        e2e_hip::launch_rmsnorm_q8_1(d_x_, layers_[0].attn_norm, norm_f32_ptr, d_xq8_, H, eps, stream_);

        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
          const auto& lw = layers_[l];
          const bool is_global = GlimmerConfig::is_global_layer(l);
          const int is_swa = is_global ? 0 : 1;
          const int kv_slot = is_swa ? (pos & static_cast<int>(cfg_.swa_window - 1)) : pos;

          e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_q, d_xq8_, d_q_, Q, H, stream_);
          apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

          e2e_hip::launch_gemv_q8_0_q8_1_fused_kv(lw.w_k, lw.w_v, d_xq8_, d_k_, d_v_, KV, H, stream_);
          apply_lora_proj(l, 1, d_norm_, d_k_, H, KV);
          apply_lora_proj(l, 2, d_norm_, d_v_, H, KV);

          e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_gate, d_xq8_, d_gate_, Q, H, stream_);
          apply_lora_proj(l, 3, d_norm_, d_gate_, H, Q);

          if (indirect) {
            e2e_hip::launch_qknorm_rope_kvstore_indirect(
                d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                d_k_caches_[l], d_v_caches_[l], d_step_state_,
                is_swa, static_cast<int>(cfg_.swa_window), cfg_.rope_theta_local, eps, stream_);
            e2e_hip::launch_gqa16_attn_gated_indirect(
                d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
                d_attn_out_, d_step_state_, is_swa, static_cast<int>(cfg_.swa_window), stream_);
          } else {
            e2e_hip::launch_qknorm_rope_kvstore(
                d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                d_k_caches_[l], d_v_caches_[l],
                pos, kv_slot, is_swa, cfg_.rope_theta_local, eps, stream_);
            e2e_hip::launch_gqa16_attn_gated(
                d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
                d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), stream_);
          }

          e2e_hip::launch_quantize_f32_to_q8_1(d_attn_out_, d_xq8_, Q, stream_);
          e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_o, d_xq8_, d_proj_out_, H, Q, stream_);
          apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);

          e2e_hip::launch_post_norm_res_next_norm_q8_1(
              d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm,
              norm_f32_ptr, d_xq8_, H, cfg_.post_norm_eps, eps, stream_);

          if (!has_ffn_gate_up_lora(l)) {
            e2e_hip::launch_gemv_iq3xxs_q8_1_fused_gate_up_silu(
                lw.w_ffn_gate, lw.w_ffn_up, d_xq8_, d_ffn_gate_, d_xq8_out_, I, H, stream_);
          } else {
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_gate, d_xq8_, d_ffn_gate_, I, H, stream_);
            apply_lora_proj(l, 5, d_norm_, d_ffn_gate_, H, I);
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_up, d_xq8_, d_ffn_up_, I, H, stream_);
            apply_lora_proj(l, 6, d_norm_, d_ffn_up_, H, I);
            e2e_hip::launch_silu_mul_inplace(d_ffn_gate_, d_ffn_up_, d_ffn_gate_, I, stream_);
            e2e_hip::launch_quantize_f32_to_q8_1(d_ffn_gate_, d_xq8_out_, I, stream_);
          }

          e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_down, d_xq8_out_, d_proj_out_, H, I, stream_);
          apply_lora_proj(l, 7, d_ffn_gate_, d_proj_out_, I, H);

          const float* next_norm_w = (l + 1U < cfg_.num_layers) ? layers_[l + 1U].attn_norm : d_output_norm_;
          e2e_hip::launch_post_norm_res_next_norm_q8_1(
              d_x_, d_proj_out_, lw.post_ffw_norm, next_norm_w,
              norm_f32_ptr, d_xq8_, H, cfg_.post_norm_eps, eps, stream_);
        }

        if (compute_logits) {
          e2e_hip::launch_lmhead_q4k_q8_1_softcap(
              d_lm_head_, d_xq8_, d_logits_, V, H,
              cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
          e2e_hip::launch_argmax_f32(d_logits_, V, d_argmax_id_, d_argmax_val_, stream_);
        }
      };

      if (use_hip_graph_ && compute_logits) {
        const e2e_hip::StepStateDev st{token_id, pos};
        (void)hipMemcpyAsync(d_step_state_, &st, sizeof(st), hipMemcpyHostToDevice, stream_);
        if (decode_graph_exec_ == nullptr) {
          hipGraph_t g = nullptr;
          if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
            emit_q8_1_body(true);
            if (hipStreamEndCapture(stream_, &g) == hipSuccess && g != nullptr) {
              (void)hipGraphInstantiate(&decode_graph_exec_, g, nullptr, nullptr, 0);
              (void)hipGraphDestroy(g);
            }
          }
        }
        if (decode_graph_exec_ != nullptr) {
          (void)hipGraphLaunch(decode_graph_exec_, stream_);
        } else {
          emit_q8_1_body(true);
        }
        int32_t next_id = 0;
        (void)hipMemcpyAsync(&next_id, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        return next_id;
      }

      emit_q8_1_body(false);
      if (!compute_logits) return -1;
      int32_t next_id = 0;
      (void)hipMemcpyAsync(&next_id, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
      return next_id;
    }

    // Wave 3 RDNA3 fdot2 + 4 KiB FP16-LUT + Branchless XOR-Sign Path (default ON)
    if (use_fdot2_) {
      e2e_hip::launch_rmsnorm(d_x_, layers_[0].attn_norm, d_norm_, H, eps, stream_);
      e2e_hip::launch_f32_to_f16(d_norm_, d_xf16_, H, stream_);

      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        const bool is_global = GlimmerConfig::is_global_layer(l);
        const int is_swa = is_global ? 0 : 1;
        const int kv_slot = is_swa ? (pos & static_cast<int>(cfg_.swa_window - 1)) : pos;

        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_q, d_xf16_, d_q_, Q, H, stream_);
        apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

        e2e_hip::launch_gemv_q8_0_fused_kv_f32(lw.w_k, lw.w_v, d_norm_, d_k_, d_v_, KV, H, stream_);
        apply_lora_proj(l, 1, d_norm_, d_k_, H, KV);
        apply_lora_proj(l, 2, d_norm_, d_v_, H, KV);

        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_gate, d_xf16_, d_gate_, Q, H, stream_);
        apply_lora_proj(l, 3, d_norm_, d_gate_, H, Q);

        e2e_hip::launch_qknorm_rope_kvstore(
            d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
            d_k_caches_[l], d_v_caches_[l],
            pos, kv_slot, is_swa, cfg_.rope_theta_local, eps, stream_);

        e2e_hip::launch_gqa16_attn_gated(
            d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
            d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), stream_);

        e2e_hip::launch_f32_to_f16(d_attn_out_, d_xf16_, Q, stream_);
        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_o, d_xf16_, d_proj_out_, H, Q, stream_);
        apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);
        e2e_hip::launch_post_norm_res_next_norm_f16(
            d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm,
            d_norm_, d_xf16_, H, cfg_.post_norm_eps, eps, stream_);

        if (!has_ffn_gate_up_lora(l)) {
          e2e_hip::launch_gemv_iq3xxs_fdot2_fused_gate_up_silu(
              lw.w_ffn_gate, lw.w_ffn_up, d_xf16_,
              loras_.empty() ? nullptr : d_ffn_gate_, d_xf16_, I, H, stream_);
        } else {
          e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_ffn_gate, d_xf16_, d_ffn_gate_, I, H, stream_);
          apply_lora_proj(l, 5, d_norm_, d_ffn_gate_, H, I);
          e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_ffn_up, d_xf16_, d_ffn_up_, I, H, stream_);
          apply_lora_proj(l, 6, d_norm_, d_ffn_up_, H, I);
          e2e_hip::launch_silu_mul_inplace(d_ffn_gate_, d_ffn_up_, d_ffn_gate_, I, stream_);
          e2e_hip::launch_f32_to_f16(d_ffn_gate_, d_xf16_, I, stream_);
        }

        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_ffn_down, d_xf16_, d_proj_out_, H, I, stream_);
        apply_lora_proj(l, 7, d_ffn_gate_, d_proj_out_, I, H);
        const float* next_norm_w = (l + 1U < cfg_.num_layers) ? layers_[l + 1U].attn_norm : d_output_norm_;
        e2e_hip::launch_post_norm_res_next_norm_f16(
            d_x_, d_proj_out_, lw.post_ffw_norm, next_norm_w,
            d_norm_, d_xf16_, H, cfg_.post_norm_eps, eps, stream_);
      }

      if (!compute_logits) return -1;

      e2e_hip::launch_lmhead_q4k_softcap(
          d_lm_head_, d_norm_, d_logits_, V, H,
          cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
      e2e_hip::launch_argmax_f32(d_logits_, V, d_argmax_id_, d_argmax_val_, stream_);

      int32_t next_id = 0;
      (void)hipMemcpyAsync(&next_id, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
      return next_id;
    }

    // Wave 2 FP32 Exact Path: fused K+V + fused PostNorm/Res/NextPreNorm + 2-row/warp IQ3_XXS & Q4_K
    e2e_hip::launch_rmsnorm(d_x_, layers_[0].attn_norm, d_norm_, H, eps, stream_);

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      const bool is_global = GlimmerConfig::is_global_layer(l);
      const int is_swa = is_global ? 0 : 1;
      const int kv_slot = is_swa ? (pos & static_cast<int>(cfg_.swa_window - 1)) : pos;

      e2e_hip::launch_gemv_iq3xxs(lw.w_q, d_norm_, d_q_, Q, H, stream_);
      apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

      e2e_hip::launch_gemv_q8_0_fused_kv_f32(lw.w_k, lw.w_v, d_norm_, d_k_, d_v_, KV, H, stream_);
      apply_lora_proj(l, 1, d_norm_, d_k_, H, KV);
      apply_lora_proj(l, 2, d_norm_, d_v_, H, KV);

      e2e_hip::launch_gemv_iq3xxs(lw.w_gate, d_norm_, d_gate_, Q, H, stream_);
      apply_lora_proj(l, 3, d_norm_, d_gate_, H, Q);

      e2e_hip::launch_qknorm_rope_kvstore(
          d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
          d_k_caches_[l], d_v_caches_[l],
          pos, kv_slot, is_swa, cfg_.rope_theta_local, eps, stream_);

      e2e_hip::launch_gqa16_attn_gated(
          d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
          d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), stream_);

      e2e_hip::launch_gemv_iq3xxs(lw.w_o, d_attn_out_, d_proj_out_, H, Q, stream_);
      apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);
      e2e_hip::launch_post_norm_res_next_norm_f32(
          d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm, d_norm_,
          H, cfg_.post_norm_eps, eps, stream_);

      if (!has_ffn_gate_up_lora(l)) {
        e2e_hip::launch_gemv_iq3xxs_fused_gate_up_silu(
            lw.w_ffn_gate, lw.w_ffn_up, d_norm_, d_ffn_gate_, I, H, stream_);
      } else {
        e2e_hip::launch_gemv_iq3xxs(lw.w_ffn_gate, d_norm_, d_ffn_gate_, I, H, stream_);
        apply_lora_proj(l, 5, d_norm_, d_ffn_gate_, H, I);
        e2e_hip::launch_gemv_iq3xxs(lw.w_ffn_up, d_norm_, d_ffn_up_, I, H, stream_);
        apply_lora_proj(l, 6, d_norm_, d_ffn_up_, H, I);
        e2e_hip::launch_silu_mul_inplace(d_ffn_gate_, d_ffn_up_, d_ffn_gate_, I, stream_);
      }

      e2e_hip::launch_gemv_iq3xxs(lw.w_ffn_down, d_ffn_gate_, d_proj_out_, H, I, stream_);
      apply_lora_proj(l, 7, d_ffn_gate_, d_proj_out_, I, H);
      const float* next_norm_w = (l + 1U < cfg_.num_layers) ? layers_[l + 1U].attn_norm : d_output_norm_;
      e2e_hip::launch_post_norm_res_next_norm_f32(
          d_x_, d_proj_out_, lw.post_ffw_norm, next_norm_w, d_norm_,
          H, cfg_.post_norm_eps, eps, stream_);
    }

    if (!compute_logits) return -1;

    e2e_hip::launch_lmhead_q4k_softcap(
        d_lm_head_, d_norm_, d_logits_, V, H,
        cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
    e2e_hip::launch_argmax_f32(d_logits_, V, d_argmax_id_, d_argmax_val_, stream_);

    int32_t next_id = 0;
    (void)hipMemcpyAsync(&next_id, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
    return next_id;
  }

  bool verify_gpu_vs_cpu(int32_t token_id) {
    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const float eps = cfg_.pre_norm_eps;

    e2e_hip::launch_embd_q4k(d_tok_embd_, token_id, d_x_, H, stream_);
    std::vector<float> gpu_emb(H);
    (void)hipMemcpyAsync(gpu_emb.data(), d_x_, H * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    std::vector<float> cpu_emb(H, 0.0f);
    const auto& emb_e = gguf_.tensors.at("token_embd.weight");
    const uint8_t* emb_row = gguf_.tensor_host_ptr(emb_e) +
        static_cast<size_t>(token_id) * (static_cast<size_t>(H) / 256ULL) * 144ULL;
    quant::dequantize_row_q4_k(emb_row, cpu_emb.data(), static_cast<size_t>(H));

    auto cmp = [](const char* label, const std::vector<float>& a, const std::vector<float>& b) {
      double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        max_err = std::max(max_err, std::abs(static_cast<double>(a[i]) - static_cast<double>(b[i])));
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
      }
      const double cos = (na > 0 && nb > 0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
      std::printf("[VERIFY] %-22s max_abs_err=%.3e  cosine=%.8f  %s\n",
                  label, max_err, cos, (cos > 0.99999 && max_err < 1e-3) ? "PASS" : "CHECK");
      return (cos > 0.99999 && max_err < 1e-3);
    };
    bool ok = cmp("embd_q4k", gpu_emb, cpu_emb);

    e2e_hip::launch_rmsnorm(d_x_, layers_[0].attn_norm, d_norm_, H, eps, stream_);
    std::vector<float> gpu_norm(H);
    (void)hipMemcpyAsync(gpu_norm.data(), d_norm_, H * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    const auto& an_e = gguf_.tensors.at("blk.0.attn_norm.weight");
    const auto* an_w = reinterpret_cast<const float*>(gguf_.tensor_host_ptr(an_e));
    double ss = 0.0;
    for (int i = 0; i < H; ++i) ss += static_cast<double>(cpu_emb[i]) * cpu_emb[i];
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / H) + eps);
    std::vector<float> cpu_norm(H);
    for (int i = 0; i < H; ++i) cpu_norm[i] = cpu_emb[i] * inv_rms * an_w[i];
    ok &= cmp("rmsnorm_blk0", gpu_norm, cpu_norm);

    e2e_hip::launch_gemv_iq3xxs(layers_[0].w_q, d_norm_, d_q_, Q, H, stream_);
    std::vector<float> gpu_q(64);
    (void)hipMemcpyAsync(gpu_q.data(), d_q_, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    const auto& wq_e = gguf_.tensors.at("blk.0.attn_q.weight");
    const uint8_t* wq_host = gguf_.tensor_host_ptr(wq_e);
    std::vector<float> row_f32(H);
    std::vector<float> cpu_q(64, 0.0f);
    for (int r = 0; r < 64; ++r) {
      quant::dequantize_row_iq3_xxs(wq_host + static_cast<size_t>(r) * (H / 256) * 98, row_f32.data(), H);
      double acc = 0.0;
      for (int k = 0; k < H; ++k) acc += static_cast<double>(row_f32[k]) * cpu_norm[k];
      cpu_q[r] = static_cast<float>(acc);
    }
    ok &= cmp("gemv_iq3xxs_q64", gpu_q, cpu_q);

    e2e_hip::launch_gemv_q8_0(layers_[0].w_k, d_norm_, d_k_, KV, H, stream_);
    std::vector<float> gpu_k(KV);
    (void)hipMemcpyAsync(gpu_k.data(), d_k_, KV * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    const auto& wk_e = gguf_.tensors.at("blk.0.attn_k.weight");
    const uint8_t* wk_host = gguf_.tensor_host_ptr(wk_e);
    std::vector<float> cpu_k(KV, 0.0f);
    for (int r = 0; r < KV; ++r) {
      const uint8_t* row_p = wk_host + static_cast<size_t>(r) * (H / 32) * 34;
      double acc = 0.0;
      for (int b = 0; b < H / 32; ++b) {
        const uint8_t* blk = row_p + b * 34;
        const uint16_t d16 = static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8U);
        const float d = quant::fp16_to_fp32_safe(d16);
        for (int j = 0; j < 32; ++j) {
          acc += static_cast<double>(d * static_cast<int8_t>(blk[2 + j])) * cpu_norm[b * 32 + j];
        }
      }
      cpu_k[r] = static_cast<float>(acc);
    }
    ok &= cmp("gemv_q8_0_k256", gpu_k, cpu_k);

    // 5. Verify LM Head Q4_K (first 64 rows, raw dot before softcap)
    const int V = static_cast<int>(cfg_.vocab_size);
    e2e_hip::launch_lmhead_q4k_softcap(d_lm_head_, d_norm_, d_logits_, V, H, 1.0f, 0.0f, stream_);
    std::vector<float> gpu_lm(64);
    (void)hipMemcpyAsync(gpu_lm.data(), d_logits_, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    const auto& lm_e = gguf_.tensors.at("output.weight");
    const uint8_t* lm_host = gguf_.tensor_host_ptr(lm_e);
    std::vector<float> cpu_lm(64, 0.0f);
    for (int r = 0; r < 64; ++r) {
      quant::dequantize_row_q4_k(lm_host + static_cast<size_t>(r) * (H / 256) * 144, row_f32.data(), H);
      double acc = 0.0;
      for (int k = 0; k < H; ++k) acc += static_cast<double>(row_f32[k]) * cpu_norm[k];
      cpu_lm[r] = static_cast<float>(acc);
    }
    ok &= cmp("lmhead_q4k_r64", gpu_lm, cpu_lm);
    return ok;
  }

  void generate_and_bench(const std::string& prompt, uint32_t max_new_tokens, bool show_text = true) {
    std::vector<int32_t> prompt_ids;
    prompt_ids.push_back(GlimmerConfig::kBosTokenId);
    if (tokenizer_loaded_) {
      std::vector<int32_t> enc;
      if (tokenizer_.encode(prompt, enc, true)) {
        prompt_ids.insert(prompt_ids.end(), enc.begin(), enc.end());
      }
    }
    if (prompt_ids.size() == 1) {
      prompt_ids.push_back(954);  // "The"
    }

    std::printf("  Prompt IDs (%zu):", prompt_ids.size());
    for (int32_t id : prompt_ids) std::printf(" %d", id);
    std::printf("\n");

    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);

    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
      const bool last = (i + 1 == prompt_ids.size());
      next_tok = forward_token(prompt_ids[i], static_cast<int>(i), last);
    }
    (void)hipStreamSynchronize(stream_);
    auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    std::vector<int32_t> gen_ids;
    gen_ids.reserve(max_new_tokens);
    gen_ids.push_back(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    int pos = static_cast<int>(prompt_ids.size());
    for (uint32_t step = 1; step < max_new_tokens; ++step) {
      if (next_tok == GlimmerConfig::kEosTokenId || next_tok == GlimmerConfig::kEotTokenId) break;
      next_tok = forward_token(next_tok, pos++, true);
      gen_ids.push_back(next_tok);
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const uint32_t dec_steps = (gen_ids.size() > 1) ? static_cast<uint32_t>(gen_ids.size() - 1) : 1U;
    const double dec_tok_s = (dec_ms > 0.0) ? (1000.0 * dec_steps / dec_ms) : 0.0;
    const double pf_tok_s = (pf_ms > 0.0) ? (1000.0 * static_cast<double>(prompt_ids.size()) / pf_ms) : 0.0;

    std::printf("Glimmer E2E GPU | load=%.2fs | weights=%.1f MiB | kv=%.1f MiB | loras=%zu | VRAM free=%.0f/%.0f MiB\n",
                load_time_s_,
                static_cast<double>(weights_slab_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(kv_slab_bytes_) / (1024.0 * 1024.0),
                loras_.size(),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::printf("  Prefill: %zu tok in %.1f ms (%.2f tok/s)\n", prompt_ids.size(), pf_ms, pf_tok_s);
    std::printf("  Decode : %u tok in %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
                dec_steps, dec_ms, dec_tok_s, dec_ms / dec_steps);
    std::printf("  Token IDs:");
    for (size_t i = 0; i < std::min<size_t>(gen_ids.size(), 24); ++i) std::printf(" %d", gen_ids[i]);
    std::printf("\n");
    if (show_text && tokenizer_loaded_) {
      std::string decoded = tokenizer_.decode(gen_ids, false);
      std::printf("  Output : %s\n", decoded.c_str());
    }
    if (std::getenv("STRATA_GLIMMER_DIAG")) {
      std::vector<float> h_logits(cfg_.vocab_size);
      (void)hipMemcpy(h_logits.data(), d_logits_, cfg_.vocab_size * sizeof(float), hipMemcpyDeviceToHost);
      std::vector<int32_t> idx(cfg_.vocab_size);
      for (uint32_t i = 0; i < cfg_.vocab_size; ++i) idx[i] = static_cast<int32_t>(i);
      std::partial_sort(idx.begin(), idx.begin() + 8, idx.end(),
                        [&](int32_t a, int32_t b) { return h_logits[a] > h_logits[b]; });
      std::printf("  [DIAG] Top-8 logits (last step): ");
      for (int k = 0; k < 8; ++k) {
        std::printf("(%d:%.3f) ", idx[k], h_logits[idx[k]]);
      }
      std::printf("\n  [DIAG] Tokyo(40171)=%.3f\n", h_logits[40171]);
      std::vector<float> h_x(cfg_.hidden_size);
      (void)hipMemcpy(h_x.data(), d_x_, cfg_.hidden_size * sizeof(float), hipMemcpyDeviceToHost);
      double ss = 0.0; float mx = 0.0f; int nans = 0;
      for (float v : h_x) { if (!std::isfinite(v)) ++nans; else { ss += double(v)*v; mx = std::max(mx, std::abs(v)); } }
      std::printf("  [DIAG] final d_x rms=%.4f max=%.4f nans=%d\n", std::sqrt(ss / cfg_.hidden_size), mx, nans);
    }
  }

  void release() {
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    loras_.clear();
    if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
    auto free_ptr = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    free_ptr(d_weights_slab_);
    free_ptr(d_kv_slab_);
    free_ptr(d_x_);
    free_ptr(d_norm_);
    free_ptr(d_q_);
    free_ptr(d_k_);
    free_ptr(d_v_);
    free_ptr(d_gate_);
    free_ptr(d_attn_out_);
    free_ptr(d_proj_out_);
    free_ptr(d_ffn_gate_);
    free_ptr(d_ffn_up_);
    free_ptr(d_logits_);
    free_ptr(d_lora_tmp_);
    free_ptr(d_xq8_);
    free_ptr(d_xq8_out_);
    free_ptr(d_xf16_);
    free_ptr(d_step_state_);
    free_ptr(d_argmax_id_);
    free_ptr(d_argmax_val_);
    gguf_.close();
  }

 private:
  GlimmerConfig cfg_{};
  uint32_t max_ctx_ = 4096;
  GgufParsedFile gguf_;
  tokenizer::GlimmerBpeTokenizer tokenizer_;
  bool tokenizer_loaded_ = false;
  double load_time_s_ = 0.0;

  hipStream_t stream_ = nullptr;
  void* d_weights_slab_ = nullptr;
  size_t weights_slab_bytes_ = 0;
  void* d_kv_slab_ = nullptr;
  size_t kv_slab_bytes_ = 0;

  const uint8_t* d_tok_embd_ = nullptr;
  const float* d_output_norm_ = nullptr;
  const uint8_t* d_lm_head_ = nullptr;
  std::vector<LayerDevicePtrs> layers_;
  std::vector<uint16_t*> d_k_caches_;
  std::vector<uint16_t*> d_v_caches_;
  std::vector<std::unique_ptr<LoadedLoraGpu>> loras_;

  float* d_x_ = nullptr;
  float* d_norm_ = nullptr;
  float* d_q_ = nullptr;
  float* d_k_ = nullptr;
  float* d_v_ = nullptr;
  float* d_gate_ = nullptr;
  float* d_attn_out_ = nullptr;
  float* d_proj_out_ = nullptr;
  float* d_ffn_gate_ = nullptr;
  float* d_ffn_up_ = nullptr;
  float* d_logits_ = nullptr;
  float* d_lora_tmp_ = nullptr;
  uint8_t* d_xq8_ = nullptr;
  uint8_t* d_xq8_out_ = nullptr;
  uint16_t* d_xf16_ = nullptr;
  e2e_hip::StepStateDev* d_step_state_ = nullptr;
  int32_t* d_argmax_id_ = nullptr;
  float* d_argmax_val_ = nullptr;
  hipGraphExec_t decode_graph_exec_ = nullptr;
  bool use_q8_1_ = true;
  bool use_fdot2_ = false;
  bool use_hip_graph_ = true;
};

}  // namespace

#endif  // STRATA_ENABLE_HIP

int run_e2e_gpu_cli(const E2ERunRequest& req) {
#ifdef STRATA_ENABLE_HIP
  if (req.model_path.empty()) {
    std::cerr << "Error: --run-gpu requires --model PATH\n";
    return 1;
  }
  GlimmerE2EGpuRunner runner;
  std::string err;
  if (!runner.load_model(req.model_path, req.max_ctx, err)) {
    std::cerr << "Error loading model on GPU: " << err << "\n";
    return 1;
  }
  for (const auto& [lpath, lscale] : req.loras) {
    if (!runner.attach_lora(lpath, lscale, err)) {
      std::cerr << "Error attaching LoRA (" << lpath << "): " << err << "\n";
      return 1;
    }
    std::cout << "[LORA] Attached " << lpath << " (scale=" << lscale << ")\n";
  }
  if (req.verify_gpu_cpu) {
    if (!runner.verify_gpu_vs_cpu(GlimmerConfig::kBosTokenId)) {
      std::cerr << "Error: GPU vs CPU verification failed\n";
      return 1;
    }
  }
  for (uint32_t rep = 0; rep < req.repeat; ++rep) {
    if (req.repeat > 1U) {
      std::cout << "--- Run " << (rep + 1U) << "/" << req.repeat << " ---\n";
    }
    runner.generate_and_bench(req.prompt_text, req.max_tokens, rep == 0U);
  }
  return 0;
#else
  (void)req;
  std::cerr << "Error: strata-glimmer was built without STRATA_ENABLE_HIP\n";
  return 1;
#endif
}

}  // namespace strata::glimmer::e2e
