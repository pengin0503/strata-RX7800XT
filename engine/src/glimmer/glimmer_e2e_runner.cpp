// ============================================================================
// Muse Glimmer 1.5 30B — Real-GGUF End-to-End RX 7800 XT (gfx1101) GPU Runner
// ============================================================================

#include "glimmer_e2e_runner.hpp"
#include "glimmer_config.hpp"
#include "glimmer_quant_dequant.hpp"
#include "glimmer_tokenizer.hpp"
#include "hip/glimmer_dflash2_gfx1101.hpp"
#include "hip/glimmer_e2e_gfx1101.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <sstream>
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
  std::unordered_map<std::string, std::vector<int32_t>> kv_i32_arr;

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
            if (key && (et == 4 || et == 5) && cnt <= 64) {
              std::vector<int32_t> vals(static_cast<size_t>(cnt));
              std::memcpy(vals.data(), base + pos, bytes);
              kv_i32_arr[*key] = std::move(vals);
            }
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

struct DFlash2LayerDevicePtrs {
  const uint8_t* wq = nullptr;             // Q4_K [4096, H]
  const uint8_t* wk = nullptr;             // Q4_K [1024, H]
  const uint8_t* wv = nullptr;             // Q4_K [1024, H]
  const uint8_t* wo = nullptr;             // Q4_K [H, 4096]
  const uint8_t* ffn_gate = nullptr;       // Q4_K [I, H]
  const uint8_t* ffn_up = nullptr;         // Q4_K [I, H]
  const uint8_t* ffn_down = nullptr;       // Q4_K [H, I]
  const float* attn_norm = nullptr;        // F32 [H]
  const float* ffn_norm = nullptr;         // F32 [H]
  const float* q_norm = nullptr;           // F32 [128]
  const float* k_norm = nullptr;           // F32 [128]
  const float* attn_conv_base = nullptr;   // F32 [2, 2, H]
  const uint16_t* attn_conv_proj = nullptr;// BF16 [1664, H]
  const float* ffn_conv_base = nullptr;    // F32 [2, 2, H]
  const uint16_t* ffn_conv_proj = nullptr; // BF16 [1664, H]
};

struct DFlash2GpuModel {
  bool loaded = false;
  int num_layers = 5;
  int block_size = 16;
  int swa_window = 2048;
  int kv_cap = 2064;  // Lean Thm 75: 2048 + 16 headroom
  int mask_token_id = 201818;
  int selector_rank = 256;
  float rope_theta = 500000.0f;
  float eps = 1e-5f;
  std::array<int, 5> target_layers = {2, 14, 26, 38, 50};

  void* d_slab = nullptr;
  size_t slab_bytes = 0;
  void* d_kv_slab = nullptr;
  size_t kv_bytes = 0;

  const uint8_t* d_fc = nullptr;           // Q4_K [H, 5*H]
  const float* d_enc_norm = nullptr;       // F32 [H]
  const float* d_out_norm = nullptr;       // F32 [H]
  const uint16_t* d_sel_hidden = nullptr;  // BF16 [256, H]
  const uint16_t* d_sel_pred = nullptr;    // BF16 [V, 256]
  const uint16_t* d_sel_succ = nullptr;    // BF16 [V, 256]
  std::vector<DFlash2LayerDevicePtrs> layers;
  std::vector<uint16_t*> d_k_ring;
  std::vector<uint16_t*> d_v_ring;

  // Scratch buffers for DFlash-2 (M <= 16)
  int32_t* d_toks = nullptr;
  float* d_h = nullptr;
  float* d_norm = nullptr;
  uint16_t* d_norm_f16 = nullptr;
  float* d_dyn = nullptr;
  uint16_t* d_conv_f16 = nullptr;
  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  uint16_t* d_attn_f16 = nullptr;
  float* d_proj = nullptr;
  uint16_t* d_ffn_f16 = nullptr;
  float* d_g_f32 = nullptr;
  uint16_t* d_g_f16 = nullptr;
  float* d_logits = nullptr;
  float* d_sel_gate = nullptr;
  float* d_part_v = nullptr;
  int32_t* d_part_i = nullptr;
  float* d_top16_v = nullptr;
  int32_t* d_top16_i = nullptr;

  void release() {
    auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fp(d_slab); fp(d_kv_slab);
    fp(d_toks); fp(d_h); fp(d_norm); fp(d_norm_f16); fp(d_dyn); fp(d_conv_f16);
    fp(d_q); fp(d_k); fp(d_v); fp(d_attn_f16); fp(d_proj); fp(d_ffn_f16);
    fp(d_g_f32); fp(d_g_f16); fp(d_logits); fp(d_sel_gate);
    fp(d_part_v); fp(d_part_i); fp(d_top16_v); fp(d_top16_i);
    layers.clear(); d_k_ring.clear(); d_v_ring.clear();
    slab_bytes = 0; kv_bytes = 0; loaded = false;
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

    const char* kvq8_env = std::getenv("STRATA_GLIMMER_KV_Q8");
    if (kvq8_env != nullptr) {
      use_q8_global_kv_ = (kvq8_env[0] != '0');
    } else {
      use_q8_global_kv_ = (max_ctx_ > 32768U);  // Auto-enable Q8_0 Global KV above 32K (256K = 1,768 MiB, Lean Thm 78)
    }

    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    swa_cap_ = cfg_.swa_window + 16U;  // 2064 slots (Lean Thm 75: M=16 verify non-aliasing)
    const size_t swa_layer_bytes = static_cast<size_t>(swa_cap_) * kv_dim * sizeof(uint16_t);
    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t swa_stride = align256(swa_layer_bytes);
    swa_kv_slab_bytes_ = static_cast<size_t>(GlimmerConfig::kNumSwaLayers) * swa_stride * 2ULL;
    if (hipMalloc(&d_swa_kv_slab_, swa_kv_slab_bytes_) != hipSuccess) {
      err = "hipMalloc failed for SWA KV cache";
      return false;
    }
    (void)hipMemset(d_swa_kv_slab_, 0, swa_kv_slab_bytes_);

    d_k_caches_.assign(cfg_.num_layers, nullptr);
    d_v_caches_.assign(cfg_.num_layers, nullptr);
    d_k_caches_q8_.assign(cfg_.num_layers, nullptr);
    d_v_caches_q8_.assign(cfg_.num_layers, nullptr);
    {
      size_t swa_off = 0;
      auto* swa_u8 = static_cast<uint8_t*>(d_swa_kv_slab_);
      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        if (!GlimmerConfig::is_global_layer(l)) {
          d_k_caches_[l] = reinterpret_cast<uint16_t*>(swa_u8 + swa_off); swa_off += swa_stride;
          d_v_caches_[l] = reinterpret_cast<uint16_t*>(swa_u8 + swa_off); swa_off += swa_stride;
        }
      }
    }

    const bool prealloc_kv = (std::getenv("STRATA_GLIMMER_PREALLOC_KV") != nullptr &&
                              std::getenv("STRATA_GLIMMER_PREALLOC_KV")[0] == '1');
    const uint32_t init_glob_cap =
        (use_q8_global_kv_ && !prealloc_kv) ? std::min<uint32_t>(max_ctx_, 32768U) : max_ctx_;
    if (!alloc_or_grow_global_kv(init_glob_cap, err)) {
      return false;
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

  bool alloc_or_grow_global_kv(uint32_t new_cap, std::string& err) {
    if (new_cap <= glob_kv_cap_ && d_kv_slab_ != nullptr) return true;
    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t per_tok_bytes = use_q8_global_kv_
        ? (static_cast<size_t>(cfg_.num_kv_heads) * 136ULL)
        : (kv_dim * sizeof(uint16_t));
    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t new_stride = align256(static_cast<size_t>(new_cap) * per_tok_bytes);
    const size_t new_bytes = static_cast<size_t>(GlimmerConfig::kNumGlobalLayers) * new_stride * 2ULL;

    void* new_slab = nullptr;
    if (hipMalloc(&new_slab, new_bytes) != hipSuccess) {
      err = "hipMalloc failed for Global KV cache (" + std::to_string(new_bytes / (1024ULL * 1024ULL)) + " MiB)";
      return false;
    }
    (void)hipMemsetAsync(new_slab, 0, new_bytes, stream_);

    const size_t old_copy_bytes = static_cast<size_t>(glob_kv_cap_) * per_tok_bytes;
    auto* dst_u8 = static_cast<uint8_t*>(new_slab);
    size_t off = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      if (!GlimmerConfig::is_global_layer(l)) continue;
      uint8_t* nk = dst_u8 + off; off += new_stride;
      uint8_t* nv = dst_u8 + off; off += new_stride;
      if (d_kv_slab_ != nullptr && old_copy_bytes > 0) {
        const void* ok = use_q8_global_kv_ ? static_cast<const void*>(d_k_caches_q8_[l])
                                           : static_cast<const void*>(d_k_caches_[l]);
        const void* ov = use_q8_global_kv_ ? static_cast<const void*>(d_v_caches_q8_[l])
                                           : static_cast<const void*>(d_v_caches_[l]);
        (void)hipMemcpyAsync(nk, ok, old_copy_bytes, hipMemcpyDeviceToDevice, stream_);
        (void)hipMemcpyAsync(nv, ov, old_copy_bytes, hipMemcpyDeviceToDevice, stream_);
      }
      if (use_q8_global_kv_) {
        d_k_caches_q8_[l] = nk;
        d_v_caches_q8_[l] = nv;
      } else {
        d_k_caches_[l] = reinterpret_cast<uint16_t*>(nk);
        d_v_caches_[l] = reinterpret_cast<uint16_t*>(nv);
      }
    }
    (void)hipStreamSynchronize(stream_);
    if (d_kv_slab_ != nullptr) (void)hipFree(d_kv_slab_);
    d_kv_slab_ = new_slab;
    glob_kv_cap_ = new_cap;
    kv_slab_bytes_ = swa_kv_slab_bytes_ + new_bytes;
    // Invalidate captured HIP graphs if KV base pointers changed
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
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

          if (is_global && use_q8_global_kv_) {
            const int32_t* pos_ptr = indirect ? &d_step_state_->pos : nullptr;
            df2_hip::launch_qknorm_kvstore_q8_batched(
                d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                d_k_caches_q8_[l], d_v_caches_q8_[l], 1, pos,
                static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
                static_cast<int>(max_ctx_), eps, stream_, pos_ptr);
            df2_hip::launch_gqa_attn_causal_gated_q8_batched(
                d_q_, d_gate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                d_attn_out_, nullptr, 1, pos, static_cast<int>(max_ctx_), stream_, pos_ptr);
          } else if (indirect) {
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

    // 6. Verify batched WMMA kernels (IQ3_XXS, Q8_0, Q4_K) at M=1 vs CPU FP32 reference
    ensure_batched_scratch(16);
    df2_hip::launch_f32_to_f16_batched(d_norm_, d_bnorm_f16_, H, stream_);
    df2_hip::launch_gemm_wmma_iq3xxs(layers_[0].w_q, d_bnorm_f16_, d_bq_, 1, Q, H, stream_);
    std::vector<float> wmma_q(64);
    (void)hipMemcpyAsync(wmma_q.data(), d_bq_, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_);
    df2_hip::launch_gemm_wmma_q8_0(layers_[0].w_k, d_bnorm_f16_, d_bk_, 1, KV, H, stream_);
    std::vector<float> wmma_k(64);
    (void)hipMemcpyAsync(wmma_k.data(), d_bk_, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_);
    df2_hip::launch_gemm_wmma_q4k(d_lm_head_, d_bnorm_f16_, d_blogits_, 1, V, H, 1.0f, 0.0f, stream_);
    std::vector<float> wmma_lm(64);
    (void)hipMemcpyAsync(wmma_lm.data(), d_blogits_, 64 * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
    ok &= cmp("wmma_iq3xxs_wq_m1", wmma_q, cpu_q);
    ok &= cmp("wmma_q8_0_wk_m1", wmma_k, cpu_k);
    // FP16 WMMA LM-Head has ~4e-3 rounding on ~20-magnitude logits (cosine=0.99999993)
    {
      double dot = 0.0, na = 0.0, nb_n = 0.0, max_e = 0.0;
      for (size_t i = 0; i < wmma_lm.size(); ++i) {
        max_e = std::max(max_e, std::abs(double(wmma_lm[i]) - double(cpu_lm[i])));
        dot += double(wmma_lm[i]) * double(cpu_lm[i]);
        na += double(wmma_lm[i]) * double(wmma_lm[i]);
        nb_n += double(cpu_lm[i]) * double(cpu_lm[i]);
      }
      const double cos = (na > 0.0 && nb_n > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb_n))) : 0.0;
      const bool pass = (cos >= 0.99999 && max_e < 1e-2);
      std::printf("[VERIFY] %-22s max_abs_err=%.3e  cosine=%.8f  %s\n",
                  "wmma_q4k_lm_m1", max_e, cos, pass ? "PASS" : "CHECK");
      ok &= pass;
    }
    return ok;
  }

  bool attach_dflash2(const std::string& df2_path, std::string& err) {
    df2_.release();
    GgufParsedFile df;
    if (!df.open(df2_path, err)) return false;

    if (df.kv_u64.count("dflash.block_count")) df2_.num_layers = static_cast<int>(df.kv_u64["dflash.block_count"]);
    if (df.kv_u64.count("dflash.block_size")) df2_.block_size = static_cast<int>(df.kv_u64["dflash.block_size"]);
    if (df.kv_u64.count("dflash.attention.sliding_window")) df2_.swa_window = static_cast<int>(df.kv_u64["dflash.attention.sliding_window"]);
    if (df.kv_u64.count("tokenizer.ggml.mask_token_id")) df2_.mask_token_id = static_cast<int>(df.kv_u64["tokenizer.ggml.mask_token_id"]);
    if (df.kv_u64.count("dflash.selector_rank")) df2_.selector_rank = static_cast<int>(df.kv_u64["dflash.selector_rank"]);
    if (df.kv_f32.count("dflash.rope.freq_base")) df2_.rope_theta = df.kv_f32["dflash.rope.freq_base"];
    if (df.kv_f32.count("dflash.attention.layer_norm_rms_epsilon")) df2_.eps = df.kv_f32["dflash.attention.layer_norm_rms_epsilon"];
    if (df.kv_i32_arr.count("dflash.target_layers") && df.kv_i32_arr["dflash.target_layers"].size() == 5) {
      for (int i = 0; i < 5; ++i) df2_.target_layers[i] = df.kv_i32_arr["dflash.target_layers"][i];
    }
    if (const char* ts = std::getenv("STRATA_GLIMMER_DF2_TAP_SHIFT")) {
      const int shift = std::atoi(ts);
      for (int i = 0; i < 5; ++i) df2_.target_layers[i] += shift;
    }
    df2_.kv_cap = df2_.swa_window + df2_.block_size;  // 2064 (Lean Thm 75)

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    layout.reserve(df.tensors.size());
    for (const auto& [name, e] : df.tensors) {
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      layout.emplace_back(name, total_bytes);
      total_bytes += e.n_bytes;
    }
    if (hipMalloc(&df2_.d_slab, total_bytes) != hipSuccess) {
      err = "hipMalloc failed for DFlash-2 weights (" + std::to_string(total_bytes / (1024 * 1024)) + " MiB)";
      return false;
    }
    df2_.slab_bytes = total_bytes;

    std::unordered_map<std::string, const void*> dev_ptrs;
    auto* slab_u8 = static_cast<uint8_t*>(df2_.d_slab);
    for (const auto& [name, off] : layout) {
      const auto& e = df.tensors.at(name);
      uint8_t* dst = slab_u8 + off;
      if (hipMemcpy(dst, df.tensor_host_ptr(e), e.n_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        err = "hipMemcpy failed for DFlash-2 tensor: " + name;
        df2_.release();
        return false;
      }
      dev_ptrs[name] = dst;
    }

    auto get_u8 = [&](const std::string& n) -> const uint8_t* {
      auto it = dev_ptrs.find(n); return it == dev_ptrs.end() ? nullptr : static_cast<const uint8_t*>(it->second);
    };
    auto get_u16 = [&](const std::string& n) -> const uint16_t* {
      auto it = dev_ptrs.find(n); return it == dev_ptrs.end() ? nullptr : static_cast<const uint16_t*>(it->second);
    };
    auto get_f32 = [&](const std::string& n) -> const float* {
      auto it = dev_ptrs.find(n); return it == dev_ptrs.end() ? nullptr : static_cast<const float*>(it->second);
    };

    df2_.d_fc = get_u8("fc.weight");
    df2_.d_enc_norm = get_f32("enc.output_norm.weight");
    df2_.d_out_norm = get_f32("output_norm.weight");
    df2_.d_sel_hidden = get_u16("selector_hidden.weight");
    df2_.d_sel_pred = get_u16("selector_predecessor.weight");
    df2_.d_sel_succ = get_u16("selector_successor.weight");
    if (!df2_.d_fc || !df2_.d_enc_norm || !df2_.d_out_norm ||
        !df2_.d_sel_hidden || !df2_.d_sel_pred || !df2_.d_sel_succ) {
      err = "missing top-level DFlash-2 tensor";
      df2_.release();
      return false;
    }

    df2_.layers.resize(static_cast<size_t>(df2_.num_layers));
    for (int l = 0; l < df2_.num_layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      auto& lw = df2_.layers[static_cast<size_t>(l)];
      lw.wq = get_u8(p + "attn_q.weight");
      lw.wk = get_u8(p + "attn_k.weight");
      lw.wv = get_u8(p + "attn_v.weight");
      lw.wo = get_u8(p + "attn_output.weight");
      lw.ffn_gate = get_u8(p + "ffn_gate.weight");
      lw.ffn_up = get_u8(p + "ffn_up.weight");
      lw.ffn_down = get_u8(p + "ffn_down.weight");
      lw.attn_norm = get_f32(p + "attn_norm.weight");
      lw.ffn_norm = get_f32(p + "ffn_norm.weight");
      lw.q_norm = get_f32(p + "attn_q_norm.weight");
      lw.k_norm = get_f32(p + "attn_k_norm.weight");
      lw.attn_conv_base = get_f32(p + "attn_conv_base");
      lw.attn_conv_proj = get_u16(p + "attn_conv_proj.weight");
      lw.ffn_conv_base = get_f32(p + "ffn_conv_base");
      lw.ffn_conv_proj = get_u16(p + "ffn_conv_proj.weight");
      if (!lw.wq || !lw.wk || !lw.wv || !lw.wo || !lw.ffn_gate || !lw.ffn_up || !lw.ffn_down ||
          !lw.attn_norm || !lw.ffn_norm || !lw.q_norm || !lw.k_norm ||
          !lw.attn_conv_base || !lw.attn_conv_proj || !lw.ffn_conv_base || !lw.ffn_conv_proj) {
        err = "missing DFlash-2 tensor in layer " + std::to_string(l);
        df2_.release();
        return false;
      }
    }

    // DFlash-2 2064-slot FP16 KV ring: 5 layers * 2064 * 8 KV * 128 * 2 (K,V) * 2 B = 40.3 MiB
    const size_t layer_kv_elems = static_cast<size_t>(df2_.kv_cap) * 8ULL * 128ULL;
    df2_.kv_bytes = static_cast<size_t>(df2_.num_layers) * layer_kv_elems * 2ULL * sizeof(uint16_t);
    if (hipMalloc(&df2_.d_kv_slab, df2_.kv_bytes) != hipSuccess) {
      err = "hipMalloc failed for DFlash-2 KV ring";
      df2_.release();
      return false;
    }
    (void)hipMemset(df2_.d_kv_slab, 0, df2_.kv_bytes);
    df2_.d_k_ring.resize(static_cast<size_t>(df2_.num_layers));
    df2_.d_v_ring.resize(static_cast<size_t>(df2_.num_layers));
    auto* kv16 = static_cast<uint16_t*>(df2_.d_kv_slab);
    for (int l = 0; l < df2_.num_layers; ++l) {
      df2_.d_k_ring[static_cast<size_t>(l)] = kv16 + static_cast<size_t>(l) * 2ULL * layer_kv_elems;
      df2_.d_v_ring[static_cast<size_t>(l)] = kv16 + (static_cast<size_t>(l) * 2ULL + 1ULL) * layer_kv_elems;
    }

    const size_t M = static_cast<size_t>(df2_.block_size);  // 16
    const size_t H = cfg_.hidden_size;
    const size_t I = cfg_.intermediate_size;
    const size_t V = cfg_.vocab_size;
    auto af = [](auto*& p, size_t n) -> bool { return hipMalloc(&p, n * sizeof(*p)) == hipSuccess; };
    if (!af(df2_.d_toks, M) || !af(df2_.d_h, M * H) || !af(df2_.d_norm, M * H) ||
        !af(df2_.d_norm_f16, M * H) || !af(df2_.d_dyn, M * 1664ULL) || !af(df2_.d_conv_f16, M * H) ||
        !af(df2_.d_q, M * 4096ULL) || !af(df2_.d_k, 64ULL * 1024ULL) || !af(df2_.d_v, 64ULL * 1024ULL) ||
        !af(df2_.d_attn_f16, M * 4096ULL) || !af(df2_.d_proj, M * H) || !af(df2_.d_ffn_f16, M * I) ||
        !af(df2_.d_g_f32, 64ULL * H) || !af(df2_.d_g_f16, 64ULL * H) ||
        !af(df2_.d_logits, (M - 1ULL) * V) || !af(df2_.d_sel_gate, (M - 1ULL) * 256ULL) ||
        !af(df2_.d_part_v, (M - 1ULL) * 64ULL * 16ULL) || !af(df2_.d_part_i, (M - 1ULL) * 64ULL * 16ULL) ||
        !af(df2_.d_top16_v, (M - 1ULL) * 16ULL) || !af(df2_.d_top16_i, (M - 1ULL) * 16ULL)) {
      err = "hipMalloc failed for DFlash-2 scratch";
      df2_.release();
      return false;
    }

    df2_.loaded = true;
    const char* rep_env = std::getenv("STRATA_GLIMMER_REPACK16");
    if (rep_env == nullptr || rep_env[0] != '0') {
      repack_weights_tile16_soa();
    }
    return true;
  }

  // Load-time 16-row Tile-SOA weight repack (0 B extra permanent VRAM, <=16 MiB transient, Lean Thm 77)
  void repack_weights_tile16_soa() {
    if (repacked16_) return;
    auto t0 = std::chrono::steady_clock::now();
    constexpr size_t kTmpBytes = 16ULL * 1024ULL * 1024ULL;
    uint8_t* d_tmp = nullptr;
    if (hipMalloc(&d_tmp, kTmpBytes) != hipSuccess) return;

    auto repack_iq3 = [&](const uint8_t* w_const, int N, int K) {
      auto* w = const_cast<uint8_t*>(w_const);
      const size_t nb = static_cast<size_t>(K >> 8);
      const size_t row_bytes = nb * 98ULL;
      int chunk_rows = static_cast<int>(kTmpBytes / row_bytes) & ~15;
      if (chunk_rows < 16) chunk_rows = 16;
      for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int cur_n = std::min(chunk_rows, N - r0);
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t bytes = static_cast<size_t>(cur_n) * row_bytes;
        df2_hip::launch_repack_iq3xxs_tile16_soa(w + off, d_tmp, cur_n, K, stream_);
        (void)hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
      }
    };

    auto repack_q4k = [&](const uint8_t* w_const, int N, int K) {
      auto* w = const_cast<uint8_t*>(w_const);
      const size_t nb = static_cast<size_t>(K >> 8);
      const size_t row_bytes = nb * 144ULL;
      int chunk_rows = static_cast<int>(kTmpBytes / row_bytes) & ~15;
      if (chunk_rows < 16) chunk_rows = 16;
      for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int cur_n = std::min(chunk_rows, N - r0);
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t bytes = static_cast<size_t>(cur_n) * row_bytes;
        df2_hip::launch_repack_q4k_tile16_soa(w + off, d_tmp, cur_n, K, stream_);
        (void)hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
      }
    };

    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);

    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      repack_iq3(lw.w_q, Q, H);
      repack_iq3(lw.w_gate, Q, H);
      repack_iq3(lw.w_o, H, Q);
      repack_iq3(lw.w_ffn_gate, I, H);
      repack_iq3(lw.w_ffn_up, I, H);
      repack_iq3(lw.w_ffn_down, H, I);
    }
    repack_q4k(d_lm_head_, V, H);

    if (df2_.loaded) {
      repack_q4k(df2_.d_fc, H, 5 * H);
      for (int l = 0; l < df2_.num_layers; ++l) {
        const auto& lw = df2_.layers[static_cast<size_t>(l)];
        repack_q4k(lw.wq, 4096, H);
        repack_q4k(lw.wk, 1024, H);
        repack_q4k(lw.wv, 1024, H);
        repack_q4k(lw.wo, H, 4096);
        repack_q4k(lw.ffn_gate, I, H);
        repack_q4k(lw.ffn_up, I, H);
        repack_q4k(lw.ffn_down, H, I);
      }
    }

    (void)hipStreamSynchronize(stream_);
    (void)hipFree(d_tmp);
    repacked16_ = true;
    auto t1 = std::chrono::steady_clock::now();
    const double rep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[REPACK16] Tile-SOA 16-row repack complete in %.1f ms (0 B extra VRAM)\n", rep_ms);
  }

  bool ensure_batched_scratch(int max_m) {
    if (batched_cap_ >= max_m) return true;
    free_batched_scratch();
    const size_t M = static_cast<size_t>(max_m);
    const size_t H = cfg_.hidden_size;
    const size_t Q = static_cast<size_t>(cfg_.num_q_heads) * cfg_.head_dim;
    const size_t KV = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t V = cfg_.vocab_size;
    const size_t M_logits = std::min<size_t>(M, 16ULL);
    auto af = [](auto*& p, size_t n) -> bool { return hipMalloc(&p, n * sizeof(*p)) == hipSuccess; };
    if (!af(d_btoks_, M) || !af(d_bx_, M * H) || !af(d_bnorm_, M * H) || !af(d_bnorm_f16_, M * H) ||
        !af(d_bq_, M * Q) || !af(d_bk_, M * KV) || !af(d_bv_, M * KV) || !af(d_bgate_, M * Q) ||
        !af(d_battn_f32_, M * Q) || !af(d_battn_f16_, M * Q) || !af(d_bproj_, M * H) ||
        !af(d_bffn_gate_, M * I) || !af(d_bffn_up_, M * I) || !af(d_bffn_f16_, M * I) ||
        !af(d_blogits_, M_logits * V) || !af(d_bargmax_, M_logits) ||
        !af(d_blora_tmp_, M * 128ULL) || !af(d_btaps_f16_, M * 5ULL * H) ||
        !af(d_bxq8_, M * (std::max(H, I) / 32ULL) * 36ULL)) {
      free_batched_scratch();
      return false;
    }
    batched_cap_ = max_m;
    return true;
  }

  void free_batched_scratch() {
    auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fp(d_btoks_); fp(d_bx_); fp(d_bnorm_); fp(d_bnorm_f16_);
    fp(d_bq_); fp(d_bk_); fp(d_bv_); fp(d_bgate_);
    fp(d_battn_f32_); fp(d_battn_f16_); fp(d_bproj_);
    fp(d_bffn_gate_); fp(d_bffn_up_); fp(d_bffn_f16_);
    fp(d_blogits_); fp(d_bargmax_); fp(d_blora_tmp_); fp(d_btaps_f16_); fp(d_bxq8_);
    batched_cap_ = 0;
  }

  void apply_loras_batched(uint32_t layer_idx, int slot, const float* d_x, float* d_y,
                           int M, int in_dim, int out_dim) {
    for (const auto& ad : loras_) {
      const auto& p = ad->layers[layer_idx][slot];
      if (!p.d_a || !p.d_b) continue;
      if (p.is_f16) {
        df2_hip::launch_lora_add_batched_f16(
            static_cast<const uint16_t*>(p.d_a), static_cast<const uint16_t*>(p.d_b),
            d_x, d_blora_tmp_, d_y, M, in_dim, out_dim, p.rank, p.scale, stream_);
      } else {
        df2_hip::launch_lora_add_batched_f32(
            static_cast<const float*>(p.d_a), static_cast<const float*>(p.d_b),
            d_x, d_blora_tmp_, d_y, M, in_dim, out_dim, p.rank, p.scale, stream_);
      }
    }
  }

  // Batched target forward (M=1..256): used for BOTH DFlash-2 M=16 verify AND WMMA Prefill!
  void enqueue_forward_batched_body(int M, int start_pos, bool capture_df2_taps,
                                    bool logits_all, bool compute_last_logit,
                                    const int32_t* d_pos_ptr) {
    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);
    const bool has_loras = !loras_.empty();

    df2_hip::launch_embd_q4k_batched(d_tok_embd_, d_btoks_, d_bx_, M, H,
                                     /*apply_embd_norm=*/has_loras ? 0 : 1,
                                     GlimmerConfig::kPreNormEps, stream_);
    if (has_loras) {
      for (const auto& ad : loras_) {
        if (ad->tok_embd.d_a && ad->tok_embd.d_b && !ad->tok_embd.is_f16) {
          df2_hip::launch_lora_embd_batched_f32(
              static_cast<const float*>(ad->tok_embd.d_a),
              static_cast<const float*>(ad->tok_embd.d_b),
              d_btoks_, ad->tok_embd.scale, d_bx_, M, H, V, ad->tok_embd.rank, stream_);
        }
      }
      df2_hip::launch_rmsnorm_batched_f16(d_bx_, nullptr, d_bx_, nullptr, M, H,
                                          GlimmerConfig::kPreNormEps, stream_);
    }

    int tap_cursor = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      if (capture_df2_taps && tap_cursor < 5 && static_cast<int>(l) == df2_.target_layers[tap_cursor]) {
        df2_hip::launch_df2_pack_tap_f16(d_bx_, d_btaps_f16_, tap_cursor, M, H, stream_);
        ++tap_cursor;
      }

      const bool is_global = GlimmerConfig::is_global_layer(l);
      const int kv_cap = is_global ? static_cast<int>(glob_kv_cap_) : static_cast<int>(swa_cap_);
      const bool has_ffn_gu_lora = has_loras && [&]() {
        for (const auto& ad : loras_) {
          if (ad->layers[l][5].d_a || ad->layers[l][6].d_a) return true;
        }
        return false;
      }();

      if (l == 0) {
        df2_hip::launch_rmsnorm_batched_f16(d_bx_, lw.attn_norm, has_loras ? d_bnorm_ : nullptr,
                                            d_bnorm_f16_, M, H, GlimmerConfig::kPreNormEps, stream_);
      }

      const bool use_sudot4_m16 = (M <= 16) && (std::getenv("STRATA_GLIMMER_M16_SUDOT4") != nullptr);
      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bnorm_f16_, d_bxq8_, M, H, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_q, d_bxq8_, d_bq_, M, Q, H, stream_);
        df2_hip::launch_gemm_wmma_q8_0(lw.w_k, d_bnorm_f16_, d_bk_, M, KV, H, stream_);
        df2_hip::launch_gemm_wmma_q8_0(lw.w_v, d_bnorm_f16_, d_bv_, M, KV, H, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_gate, d_bxq8_, d_bgate_, M, Q, H, stream_);
      } else {
        df2_hip::launch_gemm_wmma_iq3xxs_pair(lw.w_q, lw.w_gate, d_bnorm_f16_, d_bq_, d_bgate_, M, Q, H, stream_, repacked16_);
        df2_hip::launch_gemm_wmma_q8_0(lw.w_k, d_bnorm_f16_, d_bk_, M, KV, H, stream_);
        df2_hip::launch_gemm_wmma_q8_0(lw.w_v, d_bnorm_f16_, d_bv_, M, KV, H, stream_);
      }
      if (has_loras) {
        apply_loras_batched(l, 0, d_bnorm_, d_bq_, M, H, Q);
        apply_loras_batched(l, 1, d_bnorm_, d_bk_, M, H, KV);
        apply_loras_batched(l, 2, d_bnorm_, d_bv_, M, H, KV);
        apply_loras_batched(l, 3, d_bnorm_, d_bgate_, M, H, Q);
      }

      if (is_global && use_q8_global_kv_) {
        df2_hip::launch_qknorm_kvstore_q8_batched(
            d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
            d_k_caches_q8_[l], d_v_caches_q8_[l], M, start_pos,
            static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads), kv_cap,
            GlimmerConfig::kPreNormEps, stream_, d_pos_ptr);
        df2_hip::launch_gqa_attn_causal_gated_q8_batched(
            d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
            has_loras ? d_battn_f32_ : nullptr, d_battn_f16_,
            M, start_pos, kv_cap, stream_, d_pos_ptr);
      } else {
        df2_hip::launch_qknorm_rope_kvstore_batched(
            d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
            d_k_caches_[l], d_v_caches_[l], M, start_pos,
            static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads), kv_cap,
            /*apply_rope=*/is_global ? 0 : 1, /*is_neox=*/0,
            cfg_.rope_theta_local, GlimmerConfig::kPreNormEps, stream_, d_pos_ptr);

        df2_hip::launch_gqa_attn_causal_gated_batched(
            d_bq_, d_bgate_, d_k_caches_[l], d_v_caches_[l],
            has_loras ? d_battn_f32_ : nullptr, d_battn_f16_,
            M, start_pos, is_global ? 0 : 1, static_cast<int>(cfg_.swa_window), kv_cap, stream_, d_pos_ptr);
      }

      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_battn_f16_, d_bxq8_, M, Q, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_o, d_bxq8_, d_bproj_, M, H, Q, stream_);
      } else {
        df2_hip::launch_gemm_wmma_iq3xxs(lw.w_o, d_battn_f16_, d_bproj_, M, H, Q, stream_, repacked16_);
      }
      if (has_loras) apply_loras_batched(l, 4, d_battn_f32_, d_bproj_, M, Q, H);

      df2_hip::launch_post_norm_res_next_norm_batched_f16(
          d_bx_, d_bproj_, lw.post_attn_norm, lw.ffn_norm,
          has_loras ? d_bnorm_ : nullptr, d_bnorm_f16_,
          M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);

      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bnorm_f16_, d_bxq8_, M, H, stream_);
      }
      if (has_ffn_gu_lora) {
        if (use_sudot4_m16) {
          df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_gate, d_bxq8_, d_bffn_gate_, M, I, H, stream_);
          df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_up, d_bxq8_, d_bffn_up_, M, I, H, stream_);
        } else {
          df2_hip::launch_gemm_wmma_iq3xxs_pair(
              lw.w_ffn_gate, lw.w_ffn_up, d_bnorm_f16_, d_bffn_gate_, d_bffn_up_, M, I, H, stream_, repacked16_);
        }
        apply_loras_batched(l, 5, d_bnorm_, d_bffn_gate_, M, H, I);
        apply_loras_batched(l, 6, d_bnorm_, d_bffn_up_, M, H, I);
        df2_hip::launch_silu_mul_batched_f16(d_bffn_gate_, d_bffn_up_, d_bffn_gate_, d_bffn_f16_, M * I, stream_);
      } else {
        if (use_sudot4_m16) {
          df2_hip::launch_gemm_sudot4_iq3xxs_fused_gu_silu_m16(
              lw.w_ffn_gate, lw.w_ffn_up, d_bxq8_,
              has_loras ? d_bffn_gate_ : nullptr, d_bffn_f16_, M, I, H, stream_);
        } else {
          df2_hip::launch_gemm_wmma_iq3xxs_fused_gate_up_silu(
              lw.w_ffn_gate, lw.w_ffn_up, d_bnorm_f16_,
              has_loras ? d_bffn_gate_ : nullptr, d_bffn_f16_, M, I, H, stream_, repacked16_);
        }
      }

      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bffn_f16_, d_bxq8_, M, I, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_down, d_bxq8_, d_bproj_, M, H, I, stream_);
      } else {
        df2_hip::launch_gemm_wmma_iq3xxs(lw.w_ffn_down, d_bffn_f16_, d_bproj_, M, H, I, stream_, repacked16_);
      }
      if (has_loras) apply_loras_batched(l, 7, d_bffn_gate_, d_bproj_, M, I, H);

      if (l + 1 < cfg_.num_layers) {
        df2_hip::launch_post_norm_res_next_norm_batched_f16(
            d_bx_, d_bproj_, lw.post_ffw_norm, layers_[l + 1].attn_norm,
            has_loras ? d_bnorm_ : nullptr, d_bnorm_f16_,
            M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
      } else {
        df2_hip::launch_post_norm_add_residual_batched(
            d_bx_, d_bproj_, lw.post_ffw_norm, M, H, GlimmerConfig::kPostNormEps, stream_);
      }
    }

    if (logits_all) {
      df2_hip::launch_rmsnorm_batched_f16(d_bx_, d_output_norm_, nullptr, d_bnorm_f16_,
                                          M, H, GlimmerConfig::kPreNormEps, stream_);
      df2_hip::launch_gemm_wmma_q4k(d_lm_head_, d_bnorm_f16_, d_blogits_, M, V, H,
                                    cfg_.output_multiplier, cfg_.final_logit_softcap, stream_, repacked16_);
      df2_hip::launch_argmax_batched_f32(d_blogits_, M, V, d_bargmax_, stream_);
    } else if (compute_last_logit) {
      df2_hip::launch_rmsnorm_batched_f16(d_bx_ + static_cast<size_t>(M - 1) * H,
                                          d_output_norm_, nullptr, d_bnorm_f16_,
                                          1, H, GlimmerConfig::kPreNormEps, stream_);
      df2_hip::launch_gemm_wmma_q4k(d_lm_head_, d_bnorm_f16_, d_blogits_, 1, V, H,
                                    cfg_.output_multiplier, cfg_.final_logit_softcap, stream_, repacked16_);
      df2_hip::launch_argmax_batched_f32(d_blogits_, 1, V, d_bargmax_, stream_);
    }
  }

  void forward_batched(const int32_t* tokens, int M, int start_pos,
                       bool capture_df2_taps, bool logits_all,
                       std::vector<int32_t>& out_argmax) {
    const int needed_pos_end = start_pos + M;
    if (needed_pos_end > static_cast<int>(glob_kv_cap_) && glob_kv_cap_ < max_ctx_) {
      uint32_t new_cap = glob_kv_cap_;
      while (new_cap < static_cast<uint32_t>(needed_pos_end) && new_cap < max_ctx_) {
        new_cap = std::min<uint32_t>(max_ctx_, new_cap * 2U);
      }
      std::string grow_err;
      (void)alloc_or_grow_global_kv(new_cap, grow_err);
    }
    ensure_batched_scratch(std::max(M, 16));
    (void)hipMemcpyAsync(d_btoks_, tokens, static_cast<size_t>(M) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);

    const bool can_graph = use_hip_graph_ && capture_df2_taps && logits_all && (M == 16);
    if (can_graph) {
      e2e_hip::StepStateDev st{0, start_pos};
      (void)hipMemcpyAsync(d_step_state_, &st, sizeof(st), hipMemcpyHostToDevice, stream_);
      if (!verify_graph_exec_) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
          enqueue_forward_batched_body(16, 0, true, true, false, &d_step_state_->pos);
          if (hipStreamEndCapture(stream_, &graph) == hipSuccess && graph != nullptr) {
            (void)hipGraphInstantiate(&verify_graph_exec_, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
          }
        }
      }
      if (verify_graph_exec_) {
        (void)hipGraphLaunch(verify_graph_exec_, stream_);
      } else {
        enqueue_forward_batched_body(M, start_pos, capture_df2_taps, logits_all, false, nullptr);
      }
    } else {
      enqueue_forward_batched_body(M, start_pos, capture_df2_taps, logits_all, !out_argmax.empty(), nullptr);
    }

    if (logits_all) {
      out_argmax.resize(static_cast<size_t>(M));
      (void)hipMemcpyAsync(out_argmax.data(), d_bargmax_, static_cast<size_t>(M) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    } else if (!out_argmax.empty()) {
      (void)hipMemcpyAsync(out_argmax.data(), d_bargmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    }
  }

  // Commit L rows from d_btaps_f16_[row_offset .. row_offset+L-1] into DFlash-2 KV ring
  void df2_commit_context(int L, int start_pos, int tap_row_offset = 0) {
    if (!df2_.loaded || L <= 0) return;
    const int H = static_cast<int>(cfg_.hidden_size);
    const uint16_t* taps_ptr = d_btaps_f16_ + static_cast<size_t>(tap_row_offset) * (5ULL * H);
    df2_hip::launch_gemm_wmma_q4k(df2_.d_fc, taps_ptr, df2_.d_g_f32, L, H, 5 * H, 1.0f, 0.0f, stream_, repacked16_);
    df2_hip::launch_rmsnorm_batched_f16(df2_.d_g_f32, df2_.d_enc_norm, nullptr, df2_.d_g_f16,
                                        L, H, df2_.eps, stream_);
    for (int l = 0; l < df2_.num_layers; ++l) {
      const auto& lw = df2_.layers[static_cast<size_t>(l)];
      df2_hip::launch_gemm_wmma_q4k(lw.wk, df2_.d_g_f16, df2_.d_k, L, 1024, H, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_gemm_wmma_q4k(lw.wv, df2_.d_g_f16, df2_.d_v, L, 1024, H, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_df2_inject_kv(df2_.d_k, df2_.d_v, lw.k_norm,
                                    df2_.d_k_ring[static_cast<size_t>(l)],
                                    df2_.d_v_ring[static_cast<size_t>(l)],
                                    L, start_pos, df2_.kv_cap, df2_.rope_theta, df2_.eps, stream_);
    }
  }

  void enqueue_df2_draft_body(int ctx_len, int32_t anchor_tok,
                              const int32_t* d_ctx_ptr, const int32_t* d_anchor_ptr) {
    const int M = df2_.block_size;  // 16
    const int H = static_cast<int>(cfg_.hidden_size);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);

    const char* emb_env = std::getenv("STRATA_GLIMMER_DF2_EMBD_NORM");
    const int apply_emb_norm = (emb_env != nullptr && emb_env[0] == '1') ? 1 : 0;
    df2_hip::launch_embd_q4k_batched(d_tok_embd_, df2_.d_toks, df2_.d_h, M, H,
                                     apply_emb_norm, df2_.eps, stream_);

    const int df2_neox = (std::getenv("STRATA_GLIMMER_DF2_ROPE_NORM") != nullptr) ? 0 : 1;
    for (int l = 0; l < df2_.num_layers; ++l) {
      const auto& lw = df2_.layers[static_cast<size_t>(l)];
      df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, lw.attn_norm, df2_.d_norm, df2_.d_norm_f16,
                                          M, H, df2_.eps, stream_);
      df2_hip::launch_gemm_wmma_bf16(lw.attn_conv_proj, df2_.d_norm_f16, df2_.d_dyn, M, 1664, H, stream_);
      df2_hip::launch_df2_conv(df2_.d_norm, df2_.d_dyn, lw.attn_conv_base,
                               nullptr, df2_.d_conv_f16, M, H, 0, stream_);

      df2_hip::launch_gemm_wmma_q4k(lw.wq, df2_.d_conv_f16, df2_.d_q, M, 4096, H, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_gemm_wmma_q4k(lw.wk, df2_.d_conv_f16, df2_.d_k, M, 1024, H, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_gemm_wmma_q4k(lw.wv, df2_.d_conv_f16, df2_.d_v, M, 1024, H, 1.0f, 0.0f, stream_, repacked16_);

      df2_hip::launch_qknorm_rope_kvstore_batched(
          df2_.d_q, df2_.d_k, df2_.d_v, lw.q_norm, lw.k_norm, nullptr, nullptr,
          M, ctx_len, 32, 8, df2_.kv_cap, /*apply_rope=*/1, /*is_neox=*/df2_neox,
          df2_.rope_theta, df2_.eps, stream_, d_ctx_ptr);

      df2_hip::launch_df2_bidir_attn_gqa4(
          df2_.d_q, df2_.d_k, df2_.d_v,
          df2_.d_k_ring[static_cast<size_t>(l)], df2_.d_v_ring[static_cast<size_t>(l)],
          df2_.d_attn_f16, M, ctx_len, df2_.swa_window, df2_.kv_cap, stream_, d_ctx_ptr);

      df2_hip::launch_gemm_wmma_q4k(lw.wo, df2_.d_attn_f16, df2_.d_proj, M, H, 4096, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_df2_conv(df2_.d_proj, df2_.d_dyn, lw.attn_conv_base,
                               df2_.d_h, nullptr, M, H, 1, stream_);

      df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, lw.ffn_norm, df2_.d_norm, df2_.d_norm_f16,
                                          M, H, df2_.eps, stream_);
      df2_hip::launch_gemm_wmma_bf16(lw.ffn_conv_proj, df2_.d_norm_f16, df2_.d_dyn, M, 1664, H, stream_);
      df2_hip::launch_df2_conv(df2_.d_norm, df2_.d_dyn, lw.ffn_conv_base,
                               nullptr, df2_.d_conv_f16, M, H, 0, stream_);

      df2_hip::launch_gemm_wmma_q4k_fused_gate_up_silu(
          lw.ffn_gate, lw.ffn_up, df2_.d_conv_f16, df2_.d_ffn_f16, M, I, H, stream_, repacked16_);
      df2_hip::launch_gemm_wmma_q4k(lw.ffn_down, df2_.d_ffn_f16, df2_.d_proj, M, H, I, 1.0f, 0.0f, stream_, repacked16_);
      df2_hip::launch_df2_conv(df2_.d_proj, df2_.d_dyn, lw.ffn_conv_base,
                               df2_.d_h, nullptr, M, H, 1, stream_);
    }

    df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, df2_.d_out_norm, nullptr, df2_.d_norm_f16,
                                        M, H, df2_.eps, stream_);

    const int M_slots = M - 1;  // 15 slots (indices 1..15)
    const uint16_t* slots_f16 = df2_.d_norm_f16 + H;
    const char* ls_env = std::getenv("STRATA_GLIMMER_DF2_LOGIT_SCALE");
    const bool use_tgt_scale = (ls_env != nullptr && ls_env[0] != '0');
    const float lm_mult = use_tgt_scale ? cfg_.output_multiplier : 1.0f;
    const float lm_cap = (use_tgt_scale && ls_env[0] != '2') ? cfg_.final_logit_softcap : 0.0f;
    df2_hip::launch_gemm_wmma_q4k(d_lm_head_, slots_f16, df2_.d_logits, M_slots, V, H, lm_mult, lm_cap, stream_, repacked16_);
    df2_hip::launch_gemm_wmma_bf16(df2_.d_sel_hidden, slots_f16, df2_.d_sel_gate,
                                   M_slots, df2_.selector_rank, H, stream_);

    const char* sel_env = std::getenv("STRATA_GLIMMER_DF2_SELECTOR");
    const int use_selector = (sel_env == nullptr || sel_env[0] != '0') ? 1 : 0;
    df2_hip::launch_df2_topk16_and_select(
        df2_.d_logits, df2_.d_sel_gate, df2_.d_sel_pred, df2_.d_sel_succ,
        anchor_tok, M_slots, V, df2_.selector_rank,
        df2_.d_part_v, df2_.d_part_i, df2_.d_top16_v, df2_.d_top16_i,
        df2_.d_toks, use_selector, stream_, d_anchor_ptr);
  }

  // Run 5-layer non-causal DFlash-2 block-diffusion drafter -> 16-token block [anchor, d_1..d_15]
  void df2_draft_block(int32_t anchor_tok, int ctx_len, std::vector<int32_t>& out_block16) {
    const int M = df2_.block_size;  // 16
    std::array<int32_t, 16> inp_toks;
    inp_toks[0] = anchor_tok;
    for (int i = 1; i < M; ++i) inp_toks[static_cast<size_t>(i)] = df2_.mask_token_id;
    (void)hipMemcpyAsync(df2_.d_toks, inp_toks.data(), static_cast<size_t>(M) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);

    if (use_hip_graph_) {
      e2e_hip::StepStateDev st{anchor_tok, ctx_len};
      (void)hipMemcpyAsync(d_step_state_, &st, sizeof(st), hipMemcpyHostToDevice, stream_);
      if (!draft_graph_exec_) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
          enqueue_df2_draft_body(0, 0, &d_step_state_->pos, &d_step_state_->token_id);
          if (hipStreamEndCapture(stream_, &graph) == hipSuccess && graph != nullptr) {
            (void)hipGraphInstantiate(&draft_graph_exec_, graph, nullptr, nullptr, 0);
            (void)hipGraphDestroy(graph);
          }
        }
      }
      if (draft_graph_exec_) {
        (void)hipGraphLaunch(draft_graph_exec_, stream_);
      } else {
        enqueue_df2_draft_body(ctx_len, anchor_tok, nullptr, nullptr);
      }
    } else {
      enqueue_df2_draft_body(ctx_len, anchor_tok, nullptr, nullptr);
    }

    out_block16.resize(static_cast<size_t>(M));
    (void)hipMemcpyAsync(out_block16.data(), df2_.d_toks, static_cast<size_t>(M) * sizeof(int32_t),
                         hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);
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

    if (show_text) {
      std::printf("  Prompt IDs (%zu):", prompt_ids.size());
      for (size_t i = 0; i < std::min<size_t>(prompt_ids.size(), 24); ++i) std::printf(" %d", prompt_ids[i]);
      if (prompt_ids.size() > 24) std::printf(" ...");
      std::printf("\n");
    }

    const char* pf_env = std::getenv("STRATA_GLIMMER_WMMA_PREFILL");
    const bool use_wmma_pf = (pf_env == nullptr || pf_env[0] != '0') &&
                             (df2_.loaded || prompt_ids.size() >= 8);

    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (use_wmma_pf) {
      const int total_p = static_cast<int>(prompt_ids.size());
      const int chunk_sz = 64;  // Matches PF64 WMMA tile; saves ~90 MiB scratch VRAM at 256K ctx!
      const int df2_commit_start = std::max(0, total_p - df2_.swa_window);
      for (int off = 0; off < total_p; off += chunk_sz) {
        const int cur_m = std::min(chunk_sz, total_p - off);
        const bool last_chunk = (off + cur_m == total_p);
        const bool need_taps = df2_.loaded && (off + cur_m > df2_commit_start);
        std::vector<int32_t> argmax_out(last_chunk ? 1 : 0);
        forward_batched(prompt_ids.data() + off, cur_m, off, need_taps, false, argmax_out);
        if (need_taps) {
          const int c_beg = std::max(off, df2_commit_start);
          df2_commit_context(off + cur_m - c_beg, c_beg, c_beg - off);
        }
        if (last_chunk) next_tok = argmax_out[0];
      }
    } else {
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const bool last = (i + 1 == prompt_ids.size());
        next_tok = forward_token(prompt_ids[i], static_cast<int>(i), last);
      }
    }
    (void)hipStreamSynchronize(stream_);
    auto t_pf1 = std::chrono::steady_clock::now();
    const double pf_ms = std::chrono::duration<double, std::milli>(t_pf1 - t_pf0).count();

    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);

    std::vector<int32_t> gen_ids;
    gen_ids.reserve(max_new_tokens + 16);
    gen_ids.push_back(next_tok);

    auto t_dec0 = std::chrono::steady_clock::now();
    int pos = static_cast<int>(prompt_ids.size());
    uint32_t df2_rounds = 0;
    double df2_draft_ms = 0.0, df2_verify_ms = 0.0, df2_ctx_ms = 0.0;

    if (df2_.loaded) {
      std::vector<int32_t> block16;
      std::vector<int32_t> verify_argmax;
      while (gen_ids.size() < max_new_tokens) {
        if (next_tok == GlimmerConfig::kEosTokenId || next_tok == GlimmerConfig::kEotTokenId) break;
        auto td0 = std::chrono::steady_clock::now();
        df2_draft_block(next_tok, pos, block16);
        auto td1 = std::chrono::steady_clock::now();
        forward_batched(block16.data(), df2_.block_size, pos, /*capture_taps=*/true,
                        /*logits_all=*/true, verify_argmax);
        auto td2 = std::chrono::steady_clock::now();

        int accepted = 0;
        while (accepted < df2_.block_size - 1 &&
               verify_argmax[static_cast<size_t>(accepted)] == block16[static_cast<size_t>(accepted + 1)]) {
          ++accepted;
        }
        const int L = accepted + 1;  // accepted drafts + 1 bonus target token (Lean Thm 76)
        df2_commit_context(L, pos, 0);
        (void)hipStreamSynchronize(stream_);
        auto td3 = std::chrono::steady_clock::now();

        df2_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
        df2_verify_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
        df2_ctx_ms += std::chrono::duration<double, std::milli>(td3 - td2).count();
        ++df2_rounds;

        bool hit_eos = false;
        for (int k = 0; k < L && gen_ids.size() < max_new_tokens; ++k) {
          const int32_t tok = verify_argmax[static_cast<size_t>(k)];
          gen_ids.push_back(tok);
          next_tok = tok;
          if (tok == GlimmerConfig::kEosTokenId || tok == GlimmerConfig::kEotTokenId) {
            hit_eos = true;
            break;
          }
        }
        pos += L;
        if (hit_eos) break;
      }
    } else {
      for (uint32_t step = 1; step < max_new_tokens; ++step) {
        if (next_tok == GlimmerConfig::kEosTokenId || next_tok == GlimmerConfig::kEotTokenId) break;
        next_tok = forward_token(next_tok, pos++, true);
        gen_ids.push_back(next_tok);
      }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const uint32_t dec_steps = (gen_ids.size() > 1) ? static_cast<uint32_t>(gen_ids.size() - 1) : 1U;
    const double dec_tok_s = (dec_ms > 0.0) ? (1000.0 * dec_steps / dec_ms) : 0.0;
    const double pf_tok_s = (pf_ms > 0.0) ? (1000.0 * static_cast<double>(prompt_ids.size()) / pf_ms) : 0.0;

    std::printf("Glimmer E2E GPU | load=%.2fs | weights=%.1f MiB | kv=%.1f MiB | df2=%.1f MiB | loras=%zu | VRAM free=%.0f/%.0f MiB\n",
                load_time_s_,
                static_cast<double>(weights_slab_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(kv_slab_bytes_) / (1024.0 * 1024.0),
                static_cast<double>(df2_.slab_bytes + df2_.kv_bytes) / (1024.0 * 1024.0),
                loras_.size(),
                static_cast<double>(free_b) / (1024.0 * 1024.0),
                static_cast<double>(total_b) / (1024.0 * 1024.0));
    std::printf("  Prefill: %zu tok in %.1f ms (%.2f tok/s)%s\n",
                prompt_ids.size(), pf_ms, pf_tok_s, use_wmma_pf ? " [WMMA]" : "");
    std::printf("  Decode : %u tok in %.1f ms (%.2f tok/s, %.2f ms/tok)\n",
                dec_steps, dec_ms, dec_tok_s, dec_ms / dec_steps);
    if (df2_.loaded && df2_rounds > 0) {
      std::printf("  DFlash2: rounds=%u | avg_accept=%.2f tok/r | %.2f ms/r (draft=%.2f verify=%.2f ctx=%.2f)\n",
                  df2_rounds, static_cast<double>(dec_steps) / df2_rounds, dec_ms / df2_rounds,
                  df2_draft_ms / df2_rounds, df2_verify_ms / df2_rounds, df2_ctx_ms / df2_rounds);
    }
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

  // Format OpenAI chat messages using Muse Glimmer 1.5 ATEM special tokens
  std::vector<int32_t> encode_chat_messages(const std::vector<std::pair<std::string, std::string>>& messages) const {
    std::vector<int32_t> ids;
    ids.push_back(GlimmerConfig::kBosTokenId);  // 200000
    auto append_text = [&](const std::string& s) {
      if (!tokenizer_loaded_ || s.empty()) return;
      std::vector<int32_t> enc;
      if (tokenizer_.encode(s, enc, false)) {
        ids.insert(ids.end(), enc.begin(), enc.end());
      }
    };
    for (const auto& [role, content] : messages) {
      ids.push_back(GlimmerConfig::kStartTokenId);    // 200022 (<|start|>)
      append_text(role);
      ids.push_back(GlimmerConfig::kMessageTokenId);  // 200023 (<|message|>)
      append_text(content);
      ids.push_back(GlimmerConfig::kEotTokenId);      // 200008 (<|eot|>)
    }
    ids.push_back(GlimmerConfig::kStartTokenId);      // 200022
    append_text("assistant");
    ids.push_back(GlimmerConfig::kMessageTokenId);    // 200023
    return ids;
  }

  std::string decode_tokens(const std::vector<int32_t>& ids) const {
    if (!tokenizer_loaded_ || ids.empty()) return "";
    return tokenizer_.decode(ids, false);
  }

  bool set_lora_scale(size_t idx, float new_scale) {
    if (idx >= loras_.size()) return false;
    auto& ad = loras_[idx];
    ad->user_scale = new_scale;
    if (ad->tok_embd.d_a && ad->tok_embd.rank > 0) {
      ad->tok_embd.scale = (ad->alpha / static_cast<float>(ad->tok_embd.rank)) * new_scale;
    }
    for (auto& layer_arr : ad->layers) {
      for (auto& p : layer_arr) {
        if (p.d_a && p.rank > 0) {
          p.scale = (ad->alpha / static_cast<float>(p.rank)) * new_scale;
        }
      }
    }
    // Invalidate captured HIP graphs so new scale is baked in
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
    return true;
  }

  std::string status_json() const {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model\":\"muse-glimmer-1.5-30b\",\"arch\":\"muse_glimmer_1_5\""
        << ",\"dflash2\":" << (df2_.loaded ? "true" : "false")
        << ",\"repacked16\":" << (repacked16_ ? "true" : "false")
        << ",\"kv_global_q8\":" << (use_q8_global_kv_ ? "true" : "false")
        << ",\"max_ctx\":" << max_ctx_
        << ",\"glob_kv_cap\":" << glob_kv_cap_
        << ",\"vram_free_mib\":" << (free_b / (1024ULL * 1024ULL))
        << ",\"vram_total_mib\":" << (total_b / (1024ULL * 1024ULL))
        << ",\"loras\":[";
    for (size_t i = 0; i < loras_.size(); ++i) {
      if (i > 0) oss << ",";
      oss << "{\"index\":" << i << ",\"path\":\"" << loras_[i]->path
          << "\",\"scale\":" << loras_[i]->user_scale << "}";
    }
    oss << "]}";
    return oss.str();
  }

  // Real GPU streaming generation (WMMA PF64 prefill + DFlash-2 or Plain decode)
  // Calls `on_tokens(new_ids)` after every verified block / token. Returns finish_reason ("stop" or "length").
  std::string generate_stream(
      const std::vector<int32_t>& prompt_ids,
      uint32_t max_new_tokens,
      const std::function<bool(const std::vector<int32_t>&)>& on_tokens,
      uint32_t& out_gen_count) {
    out_gen_count = 0;
    if (prompt_ids.empty() || max_new_tokens == 0) return "stop";

    // Truncate if prompt exceeds max_ctx_ - 32
    const int max_p = std::max(1, static_cast<int>(max_ctx_) - 32);
    const int total_p = std::min(static_cast<int>(prompt_ids.size()), max_p);
    const int chunk_sz = 64;
    const int df2_commit_start = std::max(0, total_p - df2_.swa_window);

    int32_t next_tok = 0;
    for (int off = 0; off < total_p; off += chunk_sz) {
      const int cur_m = std::min(chunk_sz, total_p - off);
      const bool last_chunk = (off + cur_m == total_p);
      const bool need_taps = df2_.loaded && (off + cur_m > df2_commit_start);
      std::vector<int32_t> argmax_out(last_chunk ? 1 : 0);
      forward_batched(prompt_ids.data() + off, cur_m, off, need_taps, false, argmax_out);
      if (need_taps) {
        const int c_beg = std::max(off, df2_commit_start);
        df2_commit_context(off + cur_m - c_beg, c_beg, c_beg - off);
      }
      if (last_chunk) next_tok = argmax_out[0];
    }
    (void)hipStreamSynchronize(stream_);

    auto is_stop = [](int32_t t) {
      return t == GlimmerConfig::kEosTokenId || t == GlimmerConfig::kEotTokenId;
    };
    if (is_stop(next_tok)) return "stop";

    ++out_gen_count;
    if (!on_tokens({next_tok})) return "stop";

    int pos = total_p;
    if (df2_.loaded) {
      std::vector<int32_t> block16;
      std::vector<int32_t> verify_argmax;
      while (out_gen_count < max_new_tokens && pos + df2_.block_size < static_cast<int>(max_ctx_)) {
        df2_draft_block(next_tok, pos, block16);
        forward_batched(block16.data(), df2_.block_size, pos, /*capture_taps=*/true,
                        /*logits_all=*/true, verify_argmax);
        int accepted = 0;
        while (accepted < df2_.block_size - 1 &&
               verify_argmax[static_cast<size_t>(accepted)] == block16[static_cast<size_t>(accepted + 1)]) {
          ++accepted;
        }
        const int L = accepted + 1;
        df2_commit_context(L, pos, 0);
        (void)hipStreamSynchronize(stream_);

        std::vector<int32_t> chunk;
        chunk.reserve(static_cast<size_t>(L));
        bool hit_stop = false;
        for (int k = 0; k < L && out_gen_count < max_new_tokens; ++k) {
          const int32_t tok = verify_argmax[static_cast<size_t>(k)];
          if (is_stop(tok)) {
            hit_stop = true;
            break;
          }
          chunk.push_back(tok);
          next_tok = tok;
          ++out_gen_count;
        }
        pos += L;
        if (!chunk.empty() && !on_tokens(chunk)) return "stop";
        if (hit_stop) return "stop";
      }
    } else {
      while (out_gen_count < max_new_tokens && pos + 1 < static_cast<int>(max_ctx_)) {
        next_tok = forward_token(next_tok, pos++, true);
        if (is_stop(next_tok)) return "stop";
        ++out_gen_count;
        if (!on_tokens({next_tok})) return "stop";
      }
    }
    return "length";
  }

  void release() {
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
    if (draft_graph_exec_) { (void)hipGraphExecDestroy(draft_graph_exec_); draft_graph_exec_ = nullptr; }
    df2_.release();
    free_batched_scratch();
    loras_.clear();
    if (stream_) { (void)hipStreamDestroy(stream_); stream_ = nullptr; }
    auto free_ptr = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    free_ptr(d_weights_slab_);
    free_ptr(d_swa_kv_slab_);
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
  void* d_swa_kv_slab_ = nullptr;
  size_t swa_kv_slab_bytes_ = 0;
  void* d_kv_slab_ = nullptr;
  size_t kv_slab_bytes_ = 0;
  uint32_t glob_kv_cap_ = 0;

  const uint8_t* d_tok_embd_ = nullptr;
  const float* d_output_norm_ = nullptr;
  const uint8_t* d_lm_head_ = nullptr;
  std::vector<LayerDevicePtrs> layers_;
  std::vector<uint16_t*> d_k_caches_;
  std::vector<uint16_t*> d_v_caches_;
  std::vector<uint8_t*> d_k_caches_q8_;
  std::vector<uint8_t*> d_v_caches_q8_;
  uint32_t swa_cap_ = 2064;
  bool use_q8_global_kv_ = false;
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
  hipGraphExec_t verify_graph_exec_ = nullptr;
  hipGraphExec_t draft_graph_exec_ = nullptr;
  bool use_q8_1_ = true;
  bool use_fdot2_ = false;
  bool use_hip_graph_ = true;
  bool repacked16_ = false;

  DFlash2GpuModel df2_{};
  int batched_cap_ = 0;
  int32_t* d_btoks_ = nullptr;
  float* d_bx_ = nullptr;
  float* d_bnorm_ = nullptr;
  uint16_t* d_bnorm_f16_ = nullptr;
  float* d_bq_ = nullptr;
  float* d_bk_ = nullptr;
  float* d_bv_ = nullptr;
  float* d_bgate_ = nullptr;
  float* d_battn_f32_ = nullptr;
  uint16_t* d_battn_f16_ = nullptr;
  float* d_bproj_ = nullptr;
  float* d_bffn_gate_ = nullptr;
  float* d_bffn_up_ = nullptr;
  uint16_t* d_bffn_f16_ = nullptr;
  float* d_blogits_ = nullptr;
  int32_t* d_bargmax_ = nullptr;
  float* d_blora_tmp_ = nullptr;
  uint16_t* d_btaps_f16_ = nullptr;
  uint8_t* d_bxq8_ = nullptr;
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
  if (!req.dflash_model_path.empty()) {
    if (!runner.attach_dflash2(req.dflash_model_path, err)) {
      std::cerr << "Error attaching DFlash-2 (" << req.dflash_model_path << "): " << err << "\n";
      return 1;
    }
    std::cout << "[DFLASH2] Attached " << req.dflash_model_path << "\n";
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

namespace {

std::string serve_json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 16U);
  for (unsigned char ch : s) {
    switch (ch) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\b': out += "\\b"; break;
      case '\f': out += "\\f"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (ch < 0x20U) {
          static constexpr char kHex[] = "0123456789abcdef";
          out += "\\u00";
          out.push_back(kHex[(ch >> 4U) & 0x0FU]);
          out.push_back(kHex[ch & 0x0FU]);
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

bool serve_send_all(int fd, std::string_view data) {
  size_t sent = 0U;
  while (sent < data.size()) {
    const int flags =
#ifdef MSG_NOSIGNAL
        MSG_NOSIGNAL
#else
        0
#endif
        ;
    const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, flags);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    sent += static_cast<size_t>(n);
  }
  return true;
}

void serve_send_json(int fd, int status, std::string_view status_text, std::string_view body) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
      << "Content-Type: application/json\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
      << "Content-Length: " << body.size() << "\r\n"
      << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  (void)serve_send_all(fd, h);
  (void)serve_send_all(fd, body);
}

// Minimal JSON string extractor starting at `pos` pointing at '"'
bool parse_json_str(const std::string& src, size_t& pos, std::string& out) {
  if (pos >= src.size() || src[pos] != '"') return false;
  ++pos;
  out.clear();
  while (pos < src.size()) {
    char c = src[pos++];
    if (c == '"') return true;
    if (c == '\\' && pos < src.size()) {
      char e = src[pos++];
      switch (e) {
        case '"': case '\\': case '/': out.push_back(e); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'u': {
          if (pos + 4 <= src.size()) {
            uint32_t cp = 0;
            for (int k = 0; k < 4; ++k) {
              char h = src[pos++];
              cp <<= 4;
              if (h >= '0' && h <= '9') cp |= static_cast<uint32_t>(h - '0');
              else if (h >= 'a' && h <= 'f') cp |= static_cast<uint32_t>(10 + h - 'a');
              else if (h >= 'A' && h <= 'F') cp |= static_cast<uint32_t>(10 + h - 'A');
            }
            if (cp <= 0x7FU) out.push_back(static_cast<char>(cp));
            else if (cp <= 0x7FFU) {
              out.push_back(static_cast<char>(0xC0U | (cp >> 6)));
              out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
            } else {
              out.push_back(static_cast<char>(0xE0U | (cp >> 12)));
              out.push_back(static_cast<char>(0x80U | ((cp >> 6) & 0x3FU)));
              out.push_back(static_cast<char>(0x80U | (cp & 0x3FU)));
            }
          }
          break;
        }
        default: out.push_back(e); break;
      }
    } else {
      out.push_back(c);
    }
  }
  return false;
}

struct ParsedChatReq {
  std::vector<std::pair<std::string, std::string>> messages;
  uint32_t max_tokens = 1024U;
  bool stream = false;
  std::string model = "muse-glimmer-1.5-30b";
};

bool parse_openai_chat_request(const std::string& body, ParsedChatReq& out) {
  // Parse "stream": true/false
  auto find_key = [&](const std::string& key, size_t start = 0) -> size_t {
    const std::string pat = "\"" + key + "\"";
    size_t p = body.find(pat, start);
    if (p == std::string::npos) return std::string::npos;
    p = body.find(':', p + pat.size());
    if (p == std::string::npos) return std::string::npos;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t' || body[p] == '\r' || body[p] == '\n')) ++p;
    return p;
  };

  if (size_t p = find_key("stream"); p != std::string::npos) {
    out.stream = (body.compare(p, 4, "true") == 0);
  }
  for (const char* k : {"max_completion_tokens", "max_tokens"}) {
    if (size_t p = find_key(k); p != std::string::npos) {
      long v = std::strtol(body.c_str() + p, nullptr, 10);
      if (v > 0 && v <= 131072) {
        out.max_tokens = static_cast<uint32_t>(v);
        break;
      }
    }
  }
  if (size_t p = find_key("model"); p != std::string::npos && body[p] == '"') {
    std::string m;
    if (parse_json_str(body, p, m) && !m.empty()) out.model = m;
  }

  // Parse "messages": [ { "role": "...", "content": "..." | [{"type":"text","text":"..."}] }, ... ]
  size_t mp = find_key("messages");
  if (mp == std::string::npos || mp >= body.size() || body[mp] != '[') return false;
  ++mp;
  while (mp < body.size()) {
    size_t obj_start = body.find('{', mp);
    size_t arr_end = body.find(']', mp);
    if (obj_start == std::string::npos || (arr_end != std::string::npos && arr_end < obj_start)) break;
    // Find matching '}' tracking strings & nested braces
    int depth = 0;
    bool in_str = false;
    size_t pos = obj_start;
    for (; pos < body.size(); ++pos) {
      char c = body[pos];
      if (in_str) {
        if (c == '\\') ++pos;
        else if (c == '"') in_str = false;
      } else {
        if (c == '"') in_str = true;
        else if (c == '{') ++depth;
        else if (c == '}') {
          --depth;
          if (depth == 0) break;
        }
      }
    }
    if (pos >= body.size()) break;
    const std::string obj = body.substr(obj_start, pos - obj_start + 1);
    std::string role = "user";
    std::string content;
    size_t rp = obj.find("\"role\"");
    if (rp != std::string::npos) {
      rp = obj.find(':', rp + 6);
      if (rp != std::string::npos) {
        rp = obj.find('"', rp + 1);
        if (rp != std::string::npos) (void)parse_json_str(obj, rp, role);
      }
    }
    size_t cp = obj.find("\"content\"");
    if (cp != std::string::npos) {
      cp = obj.find(':', cp + 9);
      if (cp != std::string::npos) {
        ++cp;
        while (cp < obj.size() && (obj[cp] == ' ' || obj[cp] == '\t' || obj[cp] == '\r' || obj[cp] == '\n')) ++cp;
        if (cp < obj.size() && obj[cp] == '"') {
          (void)parse_json_str(obj, cp, content);
        } else if (cp < obj.size() && obj[cp] == '[') {
          // Multi-part OpenAI content array: concatenate all "text": "..." parts
          size_t tp = cp;
          while ((tp = obj.find("\"text\"", tp)) != std::string::npos) {
            tp = obj.find(':', tp + 6);
            if (tp == std::string::npos) break;
            tp = obj.find('"', tp + 1);
            if (tp == std::string::npos) break;
            std::string part;
            if (parse_json_str(obj, tp, part)) {
              if (!content.empty()) content += "\n";
              content += part;
            }
          }
        }
      }
    }
    out.messages.emplace_back(std::move(role), std::move(content));
    mp = pos + 1;
  }
  return !out.messages.empty();
}

}  // namespace

int run_e2e_gpu_serve(const E2EServeRequest& req) {
#ifdef STRATA_ENABLE_HIP
  if (req.model_path.empty()) {
    std::cerr << "Error: --serve with GPU requires --model PATH\n";
    return 1;
  }
  GlimmerE2EGpuRunner runner;
  std::string err;
  if (!runner.load_model(req.model_path, req.max_ctx, err)) {
    std::cerr << "Error loading model on GPU: " << err << "\n";
    return 1;
  }
  if (!req.dflash_model_path.empty()) {
    if (!runner.attach_dflash2(req.dflash_model_path, err)) {
      std::cerr << "Error attaching DFlash-2 (" << req.dflash_model_path << "): " << err << "\n";
      return 1;
    }
    std::cout << "[DFLASH2] Attached " << req.dflash_model_path << "\n";
  }
  for (const auto& [lpath, lscale] : req.loras) {
    if (!runner.attach_lora(lpath, lscale, err)) {
      std::cerr << "Error attaching LoRA (" << lpath << "): " << err << "\n";
      return 1;
    }
    std::cout << "[LORA] Attached " << lpath << " (scale=" << lscale << ")\n";
  }

  static volatile std::sig_atomic_t g_stop = 0;
  auto sig_fn = [](int) { g_stop = 1; };
  std::signal(SIGINT, sig_fn);
  std::signal(SIGTERM, sig_fn);

  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::cerr << "Error: socket() failed\n";
    return 1;
  }
  int opt = 1;
  (void)::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(req.port);
  if (::inet_pton(AF_INET, req.host.c_str(), &addr.sin_addr) != 1 ||
      ::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd, 16) != 0) {
    std::cerr << "Error: bind/listen failed on " << req.host << ":" << req.port << "\n";
    ::close(listen_fd);
    return 1;
  }

  std::cout << "[GLIMMER-SERVE] Listening on http://" << req.host << ":" << req.port
            << " | status=" << runner.status_json() << "\n" << std::flush;

  uint64_t req_seq = 0;
  while (g_stop == 0) {
    pollfd pfd{};
    pfd.fd = listen_fd;
    pfd.events = POLLIN;
    const int pr = ::poll(&pfd, 1, 200);
    if (pr <= 0 || (pfd.revents & POLLIN) == 0) continue;

    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    int cfd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&peer), &plen);
    if (cfd < 0) continue;

    // Read full HTTP request (headers + Content-Length body)
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;
    while (raw.size() < 4U * 1024U * 1024U) {
      ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      raw.append(buf, static_cast<size_t>(n));
      if (header_end == std::string::npos) {
        header_end = raw.find("\r\n\r\n");
        if (header_end != std::string::npos) {
          std::string hdrs = raw.substr(0, header_end);
          for (char& c : hdrs) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          size_t cl = hdrs.find("content-length:");
          if (cl != std::string::npos) {
            content_len = static_cast<size_t>(std::strtoull(hdrs.c_str() + cl + 15, nullptr, 10));
          }
        }
      }
      if (header_end != std::string::npos && raw.size() >= header_end + 4U + content_len) break;
    }

    if (header_end == std::string::npos) {
      ::close(cfd);
      continue;
    }
    const size_t line_end = raw.find("\r\n");
    const std::string req_line = raw.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
    const std::string method = (sp1 != std::string::npos) ? req_line.substr(0, sp1) : "";
    std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
        ? req_line.substr(sp1 + 1, sp2 - sp1 - 1) : "/";
    if (size_t q = path.find('?'); q != std::string::npos) path.resize(q);
    const std::string body = raw.substr(header_end + 4U, content_len);

    if (method == "OPTIONS") {
      serve_send_json(cfd, 200, "OK", "{}");
    } else if (method == "GET" && (path == "/health" || path == "/v1/status" || path == "/status")) {
      serve_send_json(cfd, 200, "OK", runner.status_json());
    } else if (method == "GET" && (path == "/v1/models" || path == "/models")) {
      std::ostringstream oss;
      oss << "{\"object\":\"list\",\"data\":[{\"id\":\"muse-glimmer-1.5-30b\",\"object\":\"model\","
          << "\"created\":1766188800,\"owned_by\":\"meta-strata-rx7800xt\","
          << "\"context_window\":" << req.max_ctx << "}]}";
      serve_send_json(cfd, 200, "OK", oss.str());
    } else if (method == "GET" && path == "/v1/lora") {
      serve_send_json(cfd, 200, "OK", runner.status_json());
    } else if (method == "POST" && path == "/v1/lora") {
      size_t ip = body.find("\"index\"");
      size_t sp = body.find("\"scale\"");
      if (ip != std::string::npos && sp != std::string::npos) {
        size_t ic = body.find(':', ip);
        size_t sc = body.find(':', sp);
        if (ic != std::string::npos && sc != std::string::npos) {
          size_t idx = static_cast<size_t>(std::strtoull(body.c_str() + ic + 1, nullptr, 10));
          float scale = std::strtof(body.c_str() + sc + 1, nullptr);
          if (runner.set_lora_scale(idx, scale)) {
            serve_send_json(cfd, 200, "OK", runner.status_json());
          } else {
            serve_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"LoRA index out of range\"}}");
          }
        } else {
          serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        }
      } else {
        serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Expected index and scale\"}}");
      }
    } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
      ParsedChatReq chat_req;
      if (!parse_openai_chat_request(body, chat_req)) {
        serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid messages payload\"}}");
      } else {
        const std::string cid = "chatcmpl-glimmer-" + std::to_string(++req_seq);
        const auto prompt_ids = runner.encode_chat_messages(chat_req.messages);
        uint32_t gen_count = 0;

        if (chat_req.stream) {
          const std::string sse_hdr =
              "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream; charset=utf-8\r\n"
              "Cache-Control: no-cache\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Connection: close\r\n\r\n";
          (void)serve_send_all(cfd, sse_hdr);

          std::vector<int32_t> all_gen;
          size_t emitted_bytes = 0;
          const std::string finish = runner.generate_stream(
              prompt_ids, chat_req.max_tokens,
              [&](const std::vector<int32_t>& chunk) -> bool {
                all_gen.insert(all_gen.end(), chunk.begin(), chunk.end());
                const std::string full = runner.decode_tokens(all_gen);
                if (full.size() <= emitted_bytes) return true;
                // Trim trailing incomplete UTF-8 multibyte sequence so streaming never emits U+FFFD
                size_t safe_end = full.size();
                size_t scan = full.size();
                size_t trail = 0;
                while (trail < 4 && scan > emitted_bytes) {
                  unsigned char c = static_cast<unsigned char>(full[scan - 1]);
                  if ((c & 0x80U) == 0) break;  // ASCII complete
                  if ((c & 0xC0U) == 0xC0U) {   // UTF-8 leading byte at scan - 1
                    size_t need = ((c & 0xE0U) == 0xC0U) ? 2 : ((c & 0xF0U) == 0xE0U) ? 3 : 4;
                    if (trail + 1 < need) safe_end = scan - 1;
                    break;
                  }
                  ++trail;
                  --scan;
                }
                if (safe_end <= emitted_bytes) return true;
                const std::string delta = full.substr(emitted_bytes, safe_end - emitted_bytes);
                emitted_bytes = safe_end;
                std::ostringstream frame;
                frame << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                      << "\"model\":\"" << serve_json_escape(chat_req.model) << "\","
                      << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                      << serve_json_escape(delta) << "\"},\"finish_reason\":null}]}\n\n";
                return serve_send_all(cfd, frame.str());
              },
              gen_count);

          std::ostringstream done;
          done << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
               << "\"model\":\"" << serve_json_escape(chat_req.model) << "\","
               << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << finish << "\"}],"
               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
               << ",\"completion_tokens\":" << gen_count
               << ",\"total_tokens\":" << (prompt_ids.size() + gen_count) << "}}\n\n"
               << "data: [DONE]\n\n";
          (void)serve_send_all(cfd, done.str());
        } else {
          std::vector<int32_t> all_gen;
          const std::string finish = runner.generate_stream(
              prompt_ids, chat_req.max_tokens,
              [&](const std::vector<int32_t>& chunk) -> bool {
                all_gen.insert(all_gen.end(), chunk.begin(), chunk.end());
                return true;
              },
              gen_count);
          const std::string full_text = runner.decode_tokens(all_gen);
          std::ostringstream resp;
          resp << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\","
               << "\"model\":\"" << serve_json_escape(chat_req.model) << "\","
               << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
               << serve_json_escape(full_text) << "\"},\"finish_reason\":\"" << finish << "\"}],"
               << "\"usage\":{\"prompt_tokens\":" << prompt_ids.size()
               << ",\"completion_tokens\":" << gen_count
               << ",\"total_tokens\":" << (prompt_ids.size() + gen_count) << "}}";
          serve_send_json(cfd, 200, "OK", resp.str());
        }
      }
    } else {
      serve_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Not Found\"}}");
    }
    ::close(cfd);
  }

  ::close(listen_fd);
  return 0;
#else
  (void)req;
  std::cerr << "Error: strata-glimmer was built without STRATA_ENABLE_HIP\n";
  return 1;
#endif
}

}  // namespace strata::glimmer::e2e
