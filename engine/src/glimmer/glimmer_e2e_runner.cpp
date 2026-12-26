// ============================================================================
// Muse Glimmer 1.5 30B — Real-GGUF End-to-End RX 7800 XT (gfx1101) GPU Runner
// ============================================================================

#include "glimmer_e2e_runner.hpp"
#include "../common/env_util.hpp"
#include "strata/memory/r22_kv_zero_copy_rollback.hpp"
#include "glimmer_dflash2_zero_entropy_tree.hpp"
#include "glimmer_dflash2_adaptive_width.hpp"
#include "glimmer_history_proposal.hpp"
#include "glimmer_serve_prefix_reuse.hpp"
#include "glimmer_serve_sse_utils.hpp"
#include "glimmer_config.hpp"
#include "glimmer_rx7800xt_guard.hpp"
#include "glimmer_quant_dequant.hpp"
#include "strata/quant/fp16.hpp"
#include "glimmer_tokenizer.hpp"
#include "glimmer_chat_template.hpp"
#include "hip/glimmer_dflash2_gfx1101.hpp"
#include "hip/glimmer_e2e_gfx1101.hpp"
#include "glimmer_runner_w2_wiring.hpp"
#include "hip/glimmer_w7_hotpath_dispatch_gfx1101.hpp"
#include "glimmer_cpu_embd_lookup.hpp"
#include "glimmer_vision_pipeline.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
// ROCm 7+/10.2 deprecation guard (ported from upstream v0.2.38 664b737c): use hipFreeHost on HIP >= 7.
#ifndef STRATA_GLIMMER_HIP_FREE_HOST_DEFINED
#define STRATA_GLIMMER_HIP_FREE_HOST_DEFINED
static inline hipError_t strata_glimmer_hip_free_host(void* ptr) noexcept {
#if defined(HIP_VERSION_MAJOR) && HIP_VERSION_MAJOR >= 7
  return hipFreeHost(ptr);
#else
  return hipHostFree(ptr);
#endif
}
#endif
#endif

#include <arpa/inet.h>
#include <cstdlib>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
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
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave s11p77: 16 GiB HIP Graph capture bucket cap & skippable node invariants.
static_assert(::strata::gfx1101::ext_wave5::compute_capture_buckets(16u, true).count == 4u);
static_assert(::strata::gfx1101::ext_wave5::is_skippable_graph_node_kind(
                  ::strata::gfx1101::ext_wave5::GraphNodeKind::Kernel));
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::glimmer::e2e {

#ifdef STRATA_ENABLE_HIP

namespace {

namespace w5 = ::strata::gfx1101::ext_wave5;

[[nodiscard]] inline w5::GraphNodeKind map_hip_graph_node_kind(hipGraphNodeType t) noexcept {
  switch (t) {
    case hipGraphNodeTypeKernel: return w5::GraphNodeKind::Kernel;
    case hipGraphNodeTypeMemcpy: return w5::GraphNodeKind::Memcpy;
    case hipGraphNodeTypeMemset: return w5::GraphNodeKind::Memset;
    case hipGraphNodeTypeEventRecord: return w5::GraphNodeKind::EventRecord;
    default: return w5::GraphNodeKind::Other;
  }
}

[[nodiscard]] inline bool graph_all_nodes_skippable(hipGraph_t g) noexcept {
  if (g == nullptr) return false;
  size_t n = 0;
  if (hipGraphGetNodes(g, nullptr, &n) != hipSuccess || n == 0) return false;
  std::vector<hipGraphNode_t> nodes(n);
  if (hipGraphGetNodes(g, nodes.data(), &n) != hipSuccess) return false;
  for (size_t i = 0; i < n; ++i) {
    hipGraphNodeType nt{};
    if (hipGraphNodeGetType(nodes[i], &nt) != hipSuccess) return false;
    if (!w5::is_skippable_graph_node_kind(map_hip_graph_node_kind(nt))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] inline bool is_in_capture_buckets(
    const w5::CaptureBucketList& buckets, uint32_t m) noexcept {
  for (size_t i = 0; i < buckets.count; ++i) {
    if (buckets.values[i] == m) return true;
  }
  return false;
}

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

  static bool tensor_nbytes_checked(uint32_t qtype, uint64_t n_elem, uint64_t& out) {
    uint64_t blk = 1ULL;
    uint64_t bpb = 2ULL;
    switch (qtype) {
      case 0:  blk = 1ULL;   bpb = 4ULL;   break; // F32
      case 1:  blk = 1ULL;   bpb = 2ULL;   break; // F16
      case 2:  blk = 32ULL;  bpb = 18ULL;  break; // Q4_0
      case 8:  blk = 32ULL;  bpb = 34ULL;  break; // Q8_0
      case 10: blk = 256ULL; bpb = 84ULL;  break; // Q2_K
      case 11: blk = 256ULL; bpb = 110ULL; break; // Q3_K
      case 12: blk = 256ULL; bpb = 144ULL; break; // Q4_K
      case 13: blk = 256ULL; bpb = 176ULL; break; // Q5_K
      case 14: blk = 256ULL; bpb = 210ULL; break; // Q6_K
      case 16: blk = 256ULL; bpb = 66ULL;  break; // IQ2_XXS
      case 17: blk = 256ULL; bpb = 74ULL;  break; // IQ2_XS
      case 18: blk = 256ULL; bpb = 98ULL;  break; // IQ3_XXS
      case 19: blk = 256ULL; bpb = 50ULL;  break; // IQ1_S
      case 21: blk = 256ULL; bpb = 110ULL; break; // IQ3_S
      case 22: blk = 256ULL; bpb = 82ULL;  break; // IQ2_S
      case 23: blk = 256ULL; bpb = 136ULL; break; // IQ4_XS
      case 29: blk = 256ULL; bpb = 56ULL;  break; // IQ1_M
      case 30: blk = 1ULL;   bpb = 2ULL;   break; // BF16
      case 42: blk = 64ULL;  bpb = 18ULL;  break; // Q2_0 (GSQ-RCO)
      default: blk = 1ULL;   bpb = 2ULL;   break;
    }
    const uint64_t n_blocks = n_elem / blk;
    if (bpb != 0ULL && n_blocks > std::numeric_limits<uint64_t>::max() / bpb) return false;
    out = n_blocks * bpb;
    return true;
  }

  bool open(const std::string& path, std::string& err) {
    close();
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open: " + path; return false; }
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 24) {
      ::close(fd);
      err = "cannot stat regular file: " + path;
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
    // Wave s11p38: overflow-safe bounds checks in GGUF parser.
    auto rd = [&](void* dst, size_t n) -> bool {
      if (n > file_size - pos) return false;
      std::memcpy(dst, base + pos, n);
      pos += n;
      return true;
    };
    auto rd_u32 = [&](uint32_t& v) { return rd(&v, 4); };
    auto rd_u64 = [&](uint64_t& v) { return rd(&v, 8); };
    auto rd_str = [&](std::string& s) -> bool {
      uint64_t len = 0;
      if (!rd_u64(len) || len > static_cast<uint64_t>(file_size - pos)) return false;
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
            if (cnt > static_cast<uint64_t>((file_size - pos) / kSz[et])) return false;
            const size_t bytes = static_cast<size_t>(cnt) * kSz[et];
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
              if (!rd_u64(sl) || sl > static_cast<uint64_t>(file_size - pos)) return false;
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
      if (k == "general.alignment" && kv_u64.count(k) && kv_u64[k] > 0ULL) alignment = kv_u64[k];
    }
    if (alignment == 0ULL) alignment = 32ULL;
    for (uint64_t i = 0; i < n_tensors; ++i) {
      GgufTensorEntry e{};
      if (!rd_str(e.name) || !rd_u32(e.n_dims) || e.n_dims > 4) {
        err = "failed reading tensor header";
        return false;
      }
      uint64_t ne = 1;
      for (uint32_t d = 0; d < e.n_dims; ++d) {
        if (!rd_u64(e.dims[d])) return false;
        if (e.dims[d] > 0ULL && ne > (std::numeric_limits<uint64_t>::max() / e.dims[d])) {
          err = "tensor element count overflow";
          return false;
        }
        ne *= e.dims[d];
      }
      // Ported from upstream v0.2.38 (cfa9ebd3): trim trailing singleton dims on 4D GGUF tensors.
      while (e.n_dims > 1 && e.dims[e.n_dims - 1] == 1ULL) {
        --e.n_dims;
      }
      if (!rd_u32(e.qtype) || !rd_u64(e.offset)) return false;
      if (!tensor_nbytes_checked(e.qtype, ne, e.n_bytes)) {
        err = "gguf tensor byte size overflow: " + e.name;
        return false;
      }
      tensors.emplace(e.name, std::move(e));
    }
    const uint64_t pos_u64 = static_cast<uint64_t>(pos);
    if (alignment - 1ULL > std::numeric_limits<uint64_t>::max() - pos_u64) {
      err = "gguf data_offset overflow";
      return false;
    }
    data_offset = ((pos_u64 + alignment - 1ULL) / alignment) * alignment;
    if (data_offset > static_cast<uint64_t>(file_size)) {
      err = "gguf data_offset exceeds file_size";
      return false;
    }
    for (const auto& kv : tensors) {
      const auto& te = kv.second;
      if (te.offset > static_cast<uint64_t>(file_size) - data_offset ||
          te.n_bytes > static_cast<uint64_t>(file_size) - data_offset - te.offset) {
        err = "gguf tensor exceeds file bounds: " + te.name;
        return false;
      }
    }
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
  // Wave s11p58: per-tensor GGML quantization types + mixed-qtype sibling fusion guards.
  uint32_t qtype_q = 18U;
  uint32_t qtype_k = 8U;
  uint32_t qtype_v = 8U;
  uint32_t qtype_gate = 18U;
  uint32_t qtype_o = 18U;
  uint32_t qtype_ffn_gate = 18U;
  uint32_t qtype_ffn_up = 18U;
  uint32_t qtype_ffn_down = 18U;
  [[nodiscard]] bool can_fuse_qg() const noexcept {
    return qtype_q == 18U && qtype_gate == 18U;
  }
  [[nodiscard]] bool can_fuse_kv() const noexcept {
    return qtype_k == 8U && qtype_v == 8U;
  }
  [[nodiscard]] bool can_fuse_ffn_gu() const noexcept {
    return qtype_ffn_gate == 18U && qtype_ffn_up == 18U;
  }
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

  LoadedLoraGpu() = default;
  LoadedLoraGpu(const LoadedLoraGpu&) = delete;
  LoadedLoraGpu& operator=(const LoadedLoraGpu&) = delete;
  ~LoadedLoraGpu() { release(); }
  void release() {
    if (d_slab) { (void)hipFree(d_slab); d_slab = nullptr; }
    slab_bytes = 0;
    layers.clear();
  }
};

struct DFlash2LayerDevicePtrs {
  const uint8_t* wq = nullptr;             // Q4_K/Q5_K/Q6_K [4096, H]
  const uint8_t* wk = nullptr;             // Q4_K/Q5_K/Q6_K [1024, H]
  const uint8_t* wv = nullptr;             // Q4_K/Q5_K/Q6_K [1024, H]
  const uint8_t* wo = nullptr;             // Q4_K/Q5_K/Q6_K [H, 4096]
  const uint8_t* ffn_gate = nullptr;       // Q4_K/Q5_K/Q6_K [I, H]
  const uint8_t* ffn_up = nullptr;         // Q4_K/Q5_K/Q6_K [I, H]
  const uint8_t* ffn_down = nullptr;       // Q4_K/Q5_K/Q6_K [H, I]
  uint32_t qtype_wq = 12U;
  uint32_t qtype_wk = 12U;
  uint32_t qtype_wv = 12U;
  uint32_t qtype_wo = 12U;
  uint32_t qtype_ffn_gate = 12U;
  uint32_t qtype_ffn_up = 12U;
  uint32_t qtype_ffn_down = 12U;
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
  // Wave s11p39: Pinned host RAM mirror for zero-D2H drafter offload during long prefill.
  void* h_slab_pinned = nullptr;
  bool slab_offloaded = false;
  void* d_kv_slab = nullptr;
  size_t kv_bytes = 0;

  const uint8_t* d_fc = nullptr;           // Q4_K/Q5_K/Q6_K [H, 5*H]
  uint32_t qtype_fc = 12U;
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
  bool logits_aliased = false;  // Wave s11p65: aliases runner d_blogits_ (-11.56 MiB)
  float* d_sel_gate = nullptr;
  float* d_part_v = nullptr;
  int32_t* d_part_i = nullptr;
  float* d_top16_v = nullptr;
  int32_t* d_top16_i = nullptr;

  DFlash2GpuModel() = default;
  ~DFlash2GpuModel() { release(); }
  DFlash2GpuModel(const DFlash2GpuModel&) = delete;
  DFlash2GpuModel& operator=(const DFlash2GpuModel&) = delete;
  DFlash2GpuModel(DFlash2GpuModel&&) = delete;
  DFlash2GpuModel& operator=(DFlash2GpuModel&&) = delete;

  // Wave s11p39: Update all DFlash-2 device tensor pointers when d_slab moves to a new VA.
  void rebind_slab_ptrs(const uint8_t* old_base, const uint8_t* new_base) noexcept {
    if (!old_base || !new_base || old_base == new_base) return;
    auto rebase = [old_base, new_base](auto& p) {
      if (p) {
        const auto off = static_cast<size_t>(reinterpret_cast<const uint8_t*>(p) - old_base);
        p = reinterpret_cast<std::decay_t<decltype(p)>>(const_cast<uint8_t*>(new_base + off));
      }
    };
    rebase(d_fc); rebase(d_enc_norm); rebase(d_out_norm);
    rebase(d_sel_hidden); rebase(d_sel_pred); rebase(d_sel_succ);
    for (auto& L : layers) {
      rebase(L.wq); rebase(L.wk); rebase(L.wv); rebase(L.wo);
      rebase(L.ffn_gate); rebase(L.ffn_up); rebase(L.ffn_down);
      rebase(L.attn_conv_proj); rebase(L.ffn_conv_proj);
      rebase(L.attn_norm); rebase(L.ffn_norm);
      rebase(L.q_norm); rebase(L.k_norm);
      rebase(L.attn_conv_base); rebase(L.ffn_conv_base);
    }
  }

  void release() {
    auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fp(d_slab); fp(d_kv_slab);
    if (h_slab_pinned) { (void)strata_glimmer_hip_free_host(h_slab_pinned); h_slab_pinned = nullptr; }
    fp(d_toks); fp(d_h); fp(d_norm); fp(d_norm_f16); fp(d_dyn); fp(d_conv_f16);
    fp(d_q); fp(d_k); fp(d_v); fp(d_attn_f16); fp(d_proj); fp(d_ffn_f16);
    fp(d_g_f32); fp(d_g_f16);
    if (!logits_aliased) { fp(d_logits); } else { d_logits = nullptr; }
    logits_aliased = false;
    fp(d_sel_gate);
    fp(d_part_v); fp(d_part_i); fp(d_top16_v); fp(d_top16_i);
    d_fc = nullptr; d_enc_norm = nullptr; d_out_norm = nullptr;
    d_sel_hidden = nullptr; d_sel_pred = nullptr; d_sel_succ = nullptr;
    layers.clear(); d_k_ring.clear(); d_v_ring.clear();
    slab_bytes = 0; kv_bytes = 0; slab_offloaded = false; loaded = false;
  }
};

class GlimmerE2EGpuRunner {
 public:
  GlimmerE2EGpuRunner() = default;
  ~GlimmerE2EGpuRunner() { release(); }

  bool load_model(const std::string& gguf_path, uint32_t max_ctx, std::string& err) {
    release();
    auto fail = [&](const std::string& msg) {
      err = msg;
      release();
      return false;
    };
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
    if (const auto it = gguf_.kv_u64.find("muse-glimmer.attention.sliding_window");
        it != gguf_.kv_u64.end()) {
      if (it->second == 0 || it->second > GlimmerConfig::kMaxContext)
        return fail("Invalid target SWA window");
      cfg_.swa_window = static_cast<uint32_t>(it->second);
    }
    if (gguf_.kv_f32.count("muse-glimmer.rope.freq_base"))
      cfg_.rope_theta_local = gguf_.kv_f32["muse-glimmer.rope.freq_base"];
    if (gguf_.kv_f32.count("muse-glimmer.attention.layer_norm_rms_epsilon"))
      cfg_.pre_norm_eps = gguf_.kv_f32["muse-glimmer.attention.layer_norm_rms_epsilon"];
    if (gguf_.kv_f32.count("muse-glimmer.logit_scale"))
      cfg_.output_multiplier = gguf_.kv_f32["muse-glimmer.logit_scale"];
    if (gguf_.kv_f32.count("muse-glimmer.final_logit_softcapping"))
      cfg_.final_logit_softcap = gguf_.kv_f32["muse-glimmer.final_logit_softcapping"];

    max_ctx_ = std::clamp<uint32_t>(max_ctx, cfg_.swa_window, GlimmerConfig::kMaxContext);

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
      return fail("hipStreamCreateWithFlags failed");
    }
    if (hipStreamCreateWithFlags(&stream_ctx_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&ev_tap_ready_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_ctx_done_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_draft_retire_, hipEventDisableTiming) != hipSuccess) {
      return fail("hipStreamCreateWithFlags / hipEventCreateWithFlags (ctx overlap) failed");
    }
    w5_capture_buckets_ = w5::compute_capture_buckets(16u, /*tight_16gb_vram=*/true);
    w5_step_gate_ = w5::DualEventStepGate{};

    // Wave s11p62: GPU-resident BF16 token_embd supported via launch_embd_bf16*.
    // STRATA_GLIMMER_EMBD_CPU=1 forces CPU residency; =0 forces GPU residency;
    // unset (auto) keeps BF16 token_embd on GPU when free VRAM fits all weights + 512 MiB headroom.
    const char* embd_cpu_env = std::getenv("STRATA_GLIMMER_EMBD_CPU");
    const bool embd_cpu_force_on =
        (embd_cpu_env != nullptr && embd_cpu_env[0] == '1' && embd_cpu_env[1] == '\0');
    const bool embd_cpu_force_off =
        (embd_cpu_env != nullptr && embd_cpu_env[0] == '0' && embd_cpu_env[1] == '\0');
    embd_cpu_resident_ = embd_cpu_force_on;
    if (!embd_cpu_force_on && !embd_cpu_force_off) {
      auto te_it = gguf_.tensors.find("token_embd.weight");
      if (te_it != gguf_.tensors.end() && strata::glimmer::embd::is_supported_qtype(te_it->second.qtype)) {
        size_t total_with_embd = 0;
        for (const auto& [name, e] : gguf_.tensors) {
          total_with_embd = (total_with_embd + 255ULL) & ~255ULL;
          total_with_embd += e.n_bytes;
        }
        size_t free_vram = 0, total_vram = 0;
        constexpr size_t kMinAutoHeadroomBytes = 512ULL * 1024ULL * 1024ULL;
        if (hipMemGetInfo(&free_vram, &total_vram) == hipSuccess &&
            free_vram < total_with_embd + kMinAutoHeadroomBytes) {
          embd_cpu_resident_ = true;
        }
      }
    }
    h_tok_embd_ = nullptr;

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    layout.reserve(gguf_.tensors.size());
    for (const auto& [name, e] : gguf_.tensors) {
      if (embd_cpu_resident_ && name == "token_embd.weight") {
        h_tok_embd_ = gguf_.tensor_host_ptr(e);
        h_tok_embd_tbl_ = strata::glimmer::embd::HostEmbdTable{
            h_tok_embd_, e.n_bytes, e.qtype, cfg_.vocab_size, cfg_.hidden_size};
        continue;
      }
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      layout.emplace_back(name, total_bytes);
      total_bytes += e.n_bytes;
    }

    if (hipMalloc(&d_weights_slab_, total_bytes) != hipSuccess) {
      return fail("hipMalloc failed for weights slab");
    }
    weights_slab_bytes_ = total_bytes;

    std::unordered_map<std::string, uint8_t*> dev_ptrs;
    dev_ptrs.reserve(layout.size());
    auto* slab_u8 = static_cast<uint8_t*>(d_weights_slab_);
    for (const auto& [name, off] : layout) {
      const auto& e = gguf_.tensors.at(name);
      uint8_t* dst = slab_u8 + off;
      if (hipMemcpy(dst, gguf_.tensor_host_ptr(e), e.n_bytes, hipMemcpyHostToDevice) != hipSuccess) {
        return fail("hipMemcpy failed for tensor: " + name);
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

    auto get_qtype = [&](const std::string& n, uint32_t def_qt) -> uint32_t {
      auto it = gguf_.tensors.find(n);
      return (it != gguf_.tensors.end()) ? it->second.qtype : def_qt;
    };

    d_tok_embd_ = get_u8("token_embd.weight");
    d_output_norm_ = get_f32("output_norm.weight");
    d_lm_head_ = get_u8("output.weight");
    qtype_tok_embd_ = get_qtype("token_embd.weight", 12U);
    qtype_lm_head_ = get_qtype("output.weight", 12U);
    if ((!d_tok_embd_ && !h_tok_embd_) || !d_output_norm_ || !d_lm_head_) {
      return fail("missing core embedding/output tensors");
    }
    const bool tok_embd_gpu_ok =
        (qtype_tok_embd_ == 8U || qtype_tok_embd_ == 12U ||
         qtype_tok_embd_ == 14U || qtype_tok_embd_ == 21U ||
         qtype_tok_embd_ == 30U);
    if (!embd_cpu_resident_ && !tok_embd_gpu_ok) {
      return fail("unsupported GPU token_embd.weight qtype=" + std::to_string(qtype_tok_embd_));
    }
    if (embd_cpu_resident_ && !strata::glimmer::embd::is_supported_qtype(qtype_tok_embd_)) {
      return fail("unsupported CPU token_embd.weight qtype=" + std::to_string(qtype_tok_embd_));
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
      lw.qtype_q = get_qtype(p + "attn_q.weight", 18U);
      lw.qtype_k = get_qtype(p + "attn_k.weight", 8U);
      lw.qtype_v = get_qtype(p + "attn_v.weight", 8U);
      lw.qtype_gate = get_qtype(p + "attn_gate.weight", 18U);
      lw.qtype_o = get_qtype(p + "attn_output.weight", 18U);
      lw.qtype_ffn_gate = get_qtype(p + "ffn_gate.weight", 18U);
      lw.qtype_ffn_up = get_qtype(p + "ffn_up.weight", 18U);
      lw.qtype_ffn_down = get_qtype(p + "ffn_down.weight", 18U);
      if (!lw.w_q || !lw.w_k || !lw.w_v || !lw.w_gate || !lw.w_o ||
          !lw.w_ffn_gate || !lw.w_ffn_up || !lw.w_ffn_down ||
          !lw.attn_norm || !lw.post_attn_norm || !lw.ffn_norm || !lw.post_ffw_norm ||
          !lw.attn_q_norm || !lw.attn_k_norm) {
        return fail("missing tensor in layer " + std::to_string(l));
      }
    }
    is_uniform_iq3xxs_q4k_ = (qtype_lm_head_ == 12U && qtype_tok_embd_ == 12U);
    any_unfused_kv_ = false;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      if (!lw.can_fuse_kv()) {
        any_unfused_kv_ = true;
      }
      if (lw.qtype_q != 18U || lw.qtype_k != 8U || lw.qtype_v != 8U ||
          lw.qtype_gate != 18U || lw.qtype_o != 18U ||
          lw.qtype_ffn_gate != 18U || lw.qtype_ffn_up != 18U || lw.qtype_ffn_down != 18U) {
        is_uniform_iq3xxs_q4k_ = false;
      }
    }
    const char* lmhead_w3_env = std::getenv("STRATA_GLIMMER_LMHEAD_W3");
    const bool lmhead_w3_opt_in = (lmhead_w3_env != nullptr && lmhead_w3_env[0] == '1' && lmhead_w3_env[1] == '\0');
    // Wave s11p65: Enable W3 quantized LM-Head for Q8_0 (8U) and Q6_K (14U) in addition to IQ4_XS/IQ3_S/Q3_K
    use_lmhead_w3_quant_ = (qtype_lm_head_ == 8U || qtype_lm_head_ == 14U ||
                            qtype_lm_head_ == 23U || qtype_lm_head_ == 21U || qtype_lm_head_ == 11U) ||
                           (lmhead_w3_opt_in && qtype_lm_head_ == 12U);

    const char* kvq4_env = std::getenv("STRATA_GLIMMER_GLOBAL_KV_Q4");
    use_q4_global_kv_ = (kvq4_env != nullptr && kvq4_env[0] == '1');  // Wave s11p45: opt-in 4-bit Q4_0 Global KV (72 B/head, 936 MiB @ 256K)
    const char* kvq8_env = std::getenv("STRATA_GLIMMER_KV_Q8");
    if (use_q4_global_kv_) {
      use_q8_global_kv_ = false;
    } else if (kvq8_env != nullptr) {
      use_q8_global_kv_ = (kvq8_env[0] != '0');
    } else {
      use_q8_global_kv_ = (max_ctx_ > 8192U);   // Wave s11p63: Auto-enable Q8_0 Global KV above 8K (saves 195 MiB @ 32K)
    }

    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    swa_layout_ = guard::target_swa_layout(
        cfg_.swa_window, strata::src_common::env_eq1("STRATA_GLIMMER_SWA_BULK_RING"));
    const size_t swa_layer_bytes = static_cast<size_t>(swa_layout_.batched) * kv_dim * sizeof(uint16_t);
    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t swa_stride = align256(swa_layer_bytes);
    swa_kv_slab_bytes_ = static_cast<size_t>(GlimmerConfig::kNumSwaLayers) * swa_stride * 2ULL;
    if (hipMalloc(&d_swa_kv_slab_, swa_kv_slab_bytes_) != hipSuccess) {
      return fail("hipMalloc failed for SWA KV cache");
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
        ((use_q8_global_kv_ || use_q4_global_kv_) && !prealloc_kv) ? std::min<uint32_t>(max_ctx_, 32768U) : max_ctx_;
    if (!alloc_or_grow_global_kv(init_glob_cap, err)) { release(); return false; }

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
        !alloc_f32(d_q8_splitk_ws_,
                   (std::getenv("STRATA_GLIMMER_GLOBAL_Q8_W4") &&
                    std::strcmp(std::getenv("STRATA_GLIMMER_GLOBAL_Q8_W4"), "1") == 0)
                       ? 66560ULL
                       : df2_hip::kQ8SplitKWsFloats) ||
        hipMalloc(&d_xq8_, (std::max(H, I) / 32ULL) * 36ULL) != hipSuccess ||
        hipMalloc(&d_xq8_out_, (std::max(H, I) / 32ULL) * 36ULL) != hipSuccess ||
        hipMalloc(&d_xf16_, std::max(H, I) * sizeof(uint16_t)) != hipSuccess ||
        hipMalloc(&d_step_state_, sizeof(e2e_hip::StepStateDev)) != hipSuccess ||
        hipMalloc(&d_argmax_id_, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&d_argmax_val_, sizeof(float)) != hipSuccess) {
      return fail("hipMalloc failed for activation scratch");
    }
    if (use_lmhead_w3_quant_) {
      const size_t n_tiles = (static_cast<size_t>(V) + 63ULL) / 64ULL;
      if (hipMalloc(&d_lmhead_part_val_, n_tiles * sizeof(float)) != hipSuccess ||
          hipMalloc(&d_lmhead_part_idx_, n_tiles * sizeof(int32_t)) != hipSuccess) {
        return fail("hipMalloc failed for LM-Head W3 partial argmax buffers");
      }
    }
    if (embd_cpu_resident_) {
      h_emb_row_f32_.assign(H, 0.0f);
    }
    if (const char* sl = std::getenv("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH");
        sl != nullptr && sl[0] == '1') {
      const size_t ws_floats =
          (std::getenv("STRATA_GLIMMER_GLOBAL_Q8_W4") &&
           std::strcmp(std::getenv("STRATA_GLIMMER_GLOBAL_Q8_W4"), "1") == 0)
              ? 66560ULL
              : df2_hip::kQ8SplitKWsFloats;
      (void)hipMemset(d_q8_splitk_ws_, 0, ws_floats * sizeof(float));
    }
    if (hipMalloc(reinterpret_cast<void**>(&d_verify_splitk_tickets_),
                  512ULL * sizeof(uint32_t)) == hipSuccess &&
        d_verify_splitk_tickets_ != nullptr) {
      (void)hipMemset(d_verify_splitk_tickets_, 0, 512ULL * sizeof(uint32_t));
    } else {
      d_verify_splitk_tickets_ = nullptr;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&h_block16_pinned_),
                      16ULL * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) {
      h_block16_pinned_ = nullptr;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&h_verify_argmax_pinned_),
                      16ULL * sizeof(int32_t), hipHostMallocDefault) != hipSuccess) {
      h_verify_argmax_pinned_ = nullptr;
    }
    if (hipHostMalloc(reinterpret_cast<void**>(&h_step_state_pinned_),
                      sizeof(e2e_hip::StepStateDev), hipHostMallocDefault) != hipSuccess) {
      h_step_state_pinned_ = nullptr;
    }

    const char* q8_env = std::getenv("STRATA_GLIMMER_Q8_1");
    use_q8_1_ = (q8_env == nullptr || q8_env[0] != '0');
    const char* fdot2_env = std::getenv("STRATA_GLIMMER_FDOT2");
    use_fdot2_ = (fdot2_env != nullptr && fdot2_env[0] == '1') && is_uniform_iq3xxs_q4k_;
    const char* graph_env = std::getenv("STRATA_GLIMMER_HIP_GRAPH");
    const bool graph_env_on = (graph_env == nullptr || graph_env[0] != '0');
    // Wave s11p62: Main-model HIP Graph unlocked for GPU-resident Q4_K (12) and BF16 (30) token_embd
    // including GSQ-RCO mixed 10-type models (all mixed kernels are capture-safe; KV grow hoisted).
    use_hip_graph_ = graph_env_on && !embd_cpu_resident_ &&
                     (qtype_tok_embd_ == 8U || qtype_tok_embd_ == 12U ||
                      qtype_tok_embd_ == 14U || qtype_tok_embd_ == 21U ||
                      qtype_tok_embd_ == 30U);
    use_df2_draft_graph_ = graph_env_on && !embd_cpu_resident_;
    const char* overlap_ctx_env = std::getenv("STRATA_GLIMMER_OVERLAP_CTX");
    use_overlap_ctx_ = (overlap_ctx_env == nullptr || overlap_ctx_env[0] != '0');
    const char* ze_env = std::getenv("STRATA_GLIMMER_ZE_TREE");
    use_ze_tree_ = (ze_env != nullptr && ze_env[0] == '1');  // default OFF (0)
    if (const char* m_env = std::getenv("STRATA_GLIMMER_ZE_TREE_MARGIN")) {
      const float mv = std::strtof(m_env, nullptr);
      if (std::isfinite(mv)) ze_tree_margin_ = std::max(0.0f, mv);
    }
    if (const char* b_env = std::getenv("STRATA_GLIMMER_ZE_TREE_MAX_BRANCHES")) {
      const long v = std::strtol(b_env, nullptr, 10);
      ze_tree_max_branches_ = (v > 0) ? static_cast<uint32_t>(std::min<long>(v, 14)) : 0U;
    }
    auto env_default_on = [](const char* name) {
      const char* v = std::getenv(name);
      return (v == nullptr || v[0] == '\0' || v[0] != '0');
    };
    constexpr auto env_default_off = strata::src_common::env_starts1;
    use_iq3_nobank_ = env_default_on("STRATA_GLIMMER_IQ3_NOBANK");
    use_iq3_skew_ = env_default_on("STRATA_GLIMMER_IQ3_SKEW");
    use_kv_splitk4_ = env_default_on("STRATA_GLIMMER_KV_SPLITK4");
    use_gsq_no_wmma_ = (std::getenv("STRATA_GLIMMER_GSQ_NO_WMMA") != nullptr);
    use_iq3_direct_a_ = env_default_off("STRATA_GLIMMER_IQ3_DIRECT_A");
    {
      const char* cm_env = std::getenv("STRATA_GLIMMER_IQ3_COPY_MODE");
      iq3_copy_mode_ = (cm_env != nullptr && (cm_env[0] == 'w' || cm_env[0] == 'W'))
                           ? "wave"
                           : "default";
    }
    use_lmhead_split_ = env_default_on("STRATA_GLIMMER_LMHEAD_SPLIT");
    {
      const char* bn_env = std::getenv("STRATA_GLIMMER_LMHEAD_BN");
      lmhead_bn_ = (bn_env != nullptr && bn_env[0] == '3' && bn_env[1] == '2' && bn_env[2] == '\0') ? 32 : 64;
    }
    {
      const char* f_env = std::getenv("STRATA_GLIMMER_DF2_LMHEAD_FUSED");
      const int v = (f_env != nullptr && f_env[0] != '\0') ? std::atoi(f_env) : 0;
      df2_lmhead_fused_ = (qtype_lm_head_ == 12U) ? std::max(0, std::min(2, v)) : 0;
    }
    use_fused_lora16_ = env_default_on("STRATA_GLIMMER_FUSED_LORA16");
    use_lora_shared_x_ = env_default_off("STRATA_GLIMMER_LORA_SHARED_X");
    use_lora_packed_ = env_default_off("STRATA_GLIMMER_LORA_PACKED");
    if (env_default_off("STRATA_GLIMMER_LLAMA4_SPLIT")) {
#ifdef GLIMMER_HAVE_PCRE2
      const auto pre = gguf_.kv_str.find("tokenizer.ggml.pre");
      const bool supported = tokenizer_loaded_ && pre != gguf_.kv_str.end() && pre->second == "llama4";
      tokenizer_.enable_llama4_split(supported);
      std::fprintf(stderr, "[glimmer] llama4 pre-tokenization %s\n", supported ? "enabled" : "unsupported");
#else
      std::fprintf(stderr, "[glimmer] llama4 pre-tokenization unavailable without PCRE2\n");
#endif
    }
    use_history_ = !use_ze_tree_ && env_default_off("STRATA_GLIMMER_HISTORY");
    trace_rounds_ = env_default_off("STRATA_GLIMMER_TRACE_ROUNDS");
    use_mixed_iq3_gu_ = env_default_on("STRATA_GLIMMER_MIXED_IQ3_GU");
    use_df2_draft_fuse_ = env_default_off("STRATA_GLIMMER_DF2_DRAFT_FUSE");
    iq3_i8_wmma_mode_ = strata::glimmer::guard::parse_iq3_i8_wmma_mode(
        std::getenv(strata::glimmer::guard::kIq3I8WmmaEnvVar),
        strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
    use_iq3_i8_wmma_ =
        (iq3_i8_wmma_mode_ == strata::glimmer::guard::Iq3I8WmmaMode::kOn) ||
        (iq3_i8_wmma_mode_ == strata::glimmer::guard::Iq3I8WmmaMode::kAuto &&
         strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
    if (use_iq3_i8_wmma_) df2_hip::init_iq3_signed_grid();
    {
      const char* dlp = std::getenv("STRATA_GLIMMER_DUMP_LOGITS_PATH");
      if (dlp != nullptr && dlp[0] != '\0') {
        dump_logits_path_ = dlp;
        const char* dlr = std::getenv("STRATA_GLIMMER_DUMP_LOGITS_MAX_ROUNDS");
        const int mr = (dlr != nullptr && dlr[0] != '\0') ? std::atoi(dlr) : 1;
        dump_logits_max_rounds_ = std::max(1, mr);
        dump_logits_rounds_done_ = 0;
        dump_logits_rows_written_ = 0;
      } else {
        dump_logits_path_.clear();
        dump_logits_max_rounds_ = 0;
        dump_logits_rounds_done_ = 0;
        dump_logits_rows_written_ = 0;
      }
    }
    prefix_cache_.swa_window = static_cast<int>(cfg_.swa_window);
    prefix_cache_.has_q8_global_kv = (use_q8_global_kv_ || use_q4_global_kv_);
    prefix_cache_.invalidate(lora_epoch_);

    auto t1 = std::chrono::steady_clock::now();
    load_time_s_ = std::chrono::duration<double>(t1 - t0).count();
    return true;
  }

  bool alloc_or_grow_global_kv(uint32_t new_cap, std::string& err) {
    if (new_cap <= glob_kv_cap_ && d_kv_slab_ != nullptr) return true;
    const size_t kv_dim = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    // Wave s11p65: Asymmetric K/V per-token byte strides (ready for K8V4 asymmetric Global KV)
    const size_t per_tok_k_bytes = use_q4_global_kv_
        ? (static_cast<size_t>(cfg_.num_kv_heads) * df2_hip::kKvQ4HeadBytes)
        : (use_q8_global_kv_
               ? (static_cast<size_t>(cfg_.num_kv_heads) * 136ULL)
               : (kv_dim * sizeof(uint16_t)));
    const size_t per_tok_v_bytes = use_q4_global_kv_
        ? (static_cast<size_t>(cfg_.num_kv_heads) * df2_hip::kKvQ4HeadBytes)
        : (use_q8_global_kv_
               ? (static_cast<size_t>(cfg_.num_kv_heads) * 136ULL)
               : (kv_dim * sizeof(uint16_t)));
    auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t new_k_stride = align256(static_cast<size_t>(new_cap) * per_tok_k_bytes);
    const size_t new_v_stride = align256(static_cast<size_t>(new_cap) * per_tok_v_bytes);
    const size_t new_bytes = static_cast<size_t>(GlimmerConfig::kNumGlobalLayers) * (new_k_stride + new_v_stride);

    void* new_slab = nullptr;
    if (hipMalloc(&new_slab, new_bytes) != hipSuccess) {
      err = "hipMalloc failed for Global KV cache (" + std::to_string(new_bytes / (1024ULL * 1024ULL)) + " MiB)";
      return false;
    }
    hipError_t kv_err = hipMemsetAsync(new_slab, 0, new_bytes, stream_);

    const size_t old_copy_k_bytes = static_cast<size_t>(glob_kv_cap_) * per_tok_k_bytes;
    const size_t old_copy_v_bytes = static_cast<size_t>(glob_kv_cap_) * per_tok_v_bytes;
    const bool use_quant_global_kv = (use_q8_global_kv_ || use_q4_global_kv_);
    auto* dst_u8 = static_cast<uint8_t*>(new_slab);
    size_t off = 0;
    for (uint32_t l = 0; l < cfg_.num_layers && kv_err == hipSuccess; ++l) {
      if (!GlimmerConfig::is_global_layer(l)) continue;
      uint8_t* nk = dst_u8 + off; off += new_k_stride;
      uint8_t* nv = dst_u8 + off; off += new_v_stride;
      if (d_kv_slab_ != nullptr && old_copy_k_bytes > 0) {
        const void* ok = use_quant_global_kv ? static_cast<const void*>(d_k_caches_q8_[l])
                                             : static_cast<const void*>(d_k_caches_[l]);
        const void* ov = use_quant_global_kv ? static_cast<const void*>(d_v_caches_q8_[l])
                                             : static_cast<const void*>(d_v_caches_[l]);
        kv_err = hipMemcpyAsync(nk, ok, old_copy_k_bytes, hipMemcpyDeviceToDevice, stream_);
        if (kv_err == hipSuccess) {
          kv_err = hipMemcpyAsync(nv, ov, old_copy_v_bytes, hipMemcpyDeviceToDevice, stream_);
        }
      }
    }
    if (kv_err == hipSuccess) {
      kv_err = hipStreamSynchronize(stream_);
    }
    if (kv_err != hipSuccess) {
      (void)hipFree(new_slab);
      err = std::string("Global KV migration failed: ") + hipGetErrorString(kv_err);
      return false;
    }
    off = 0;
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      if (!GlimmerConfig::is_global_layer(l)) continue;
      uint8_t* nk = dst_u8 + off; off += new_k_stride;
      uint8_t* nv = dst_u8 + off; off += new_v_stride;
      if (use_quant_global_kv) {
        d_k_caches_q8_[l] = nk;
        d_v_caches_q8_[l] = nv;
      } else {
        d_k_caches_[l] = reinterpret_cast<uint16_t*>(nk);
        d_v_caches_[l] = reinterpret_cast<uint16_t*>(nv);
      }
    }
    if (d_kv_slab_ != nullptr) (void)hipFree(d_kv_slab_);
    d_kv_slab_ = new_slab;
    glob_kv_cap_ = new_cap;
    kv_slab_bytes_ = swa_kv_slab_bytes_ + new_bytes;
    // Invalidate captured HIP graphs if KV base pointers changed
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
      if (verify_graph_exec_m8_) { (void)hipGraphExecDestroy(verify_graph_exec_m8_); verify_graph_exec_m8_ = nullptr; }
      if (verify_graph_exec_m1_) { (void)hipGraphExecDestroy(verify_graph_exec_m1_); verify_graph_exec_m1_ = nullptr; }
    if (verify_pre_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_pre_tap_graph_exec_); verify_pre_tap_graph_exec_ = nullptr; }
    if (verify_post_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_post_tap_graph_exec_); verify_post_tap_graph_exec_ = nullptr; }
    if (verify_tree_graph_exec_) { (void)hipGraphExecDestroy(verify_tree_graph_exec_); verify_tree_graph_exec_ = nullptr; }
    return true;
  }

  void destroy_target_graphs() {
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
      if (verify_graph_exec_m8_) { (void)hipGraphExecDestroy(verify_graph_exec_m8_); verify_graph_exec_m8_ = nullptr; }
      if (verify_graph_exec_m1_) { (void)hipGraphExecDestroy(verify_graph_exec_m1_); verify_graph_exec_m1_ = nullptr; }
    if (verify_pre_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_pre_tap_graph_exec_); verify_pre_tap_graph_exec_ = nullptr; }
    if (verify_post_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_post_tap_graph_exec_); verify_post_tap_graph_exec_ = nullptr; }
    if (verify_tree_graph_exec_) { (void)hipGraphExecDestroy(verify_tree_graph_exec_); verify_tree_graph_exec_ = nullptr; }
    if (draft_graph_exec_) { (void)hipGraphExecDestroy(draft_graph_exec_); draft_graph_exec_ = nullptr; }
      if (draft_graph_exec_m8_) { (void)hipGraphExecDestroy(draft_graph_exec_m8_); draft_graph_exec_m8_ = nullptr; }
  }

  bool attach_lora(const std::string& lora_path, float user_scale, std::string& err) {
    if (!std::isfinite(user_scale)) {
      err = "invalid non-finite LoRA scale";
      return false;
    }
    GgufParsedFile lf;
    if (!lf.open(lora_path, err)) return false;

    auto adapter = std::make_unique<LoadedLoraGpu>();
    adapter->path = lora_path;
    adapter->user_scale = user_scale;
    if (lf.kv_f32.count("adapter.lora.alpha")) adapter->alpha = lf.kv_f32["adapter.lora.alpha"];
    else if (lf.kv_f32.count("adapter.lora_alpha")) adapter->alpha = lf.kv_f32["adapter.lora_alpha"];
    else adapter->alpha = 1.0f;
    if (!std::isfinite(adapter->alpha)) adapter->alpha = 1.0f;

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    for (const auto& [name, e] : lf.tensors) {
      if (total_bytes > std::numeric_limits<size_t>::max() - 255ULL) {
        err = "LoRA slab size overflow: " + lora_path;
        return false;
      }
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      if (e.n_bytes > std::numeric_limits<size_t>::max() - total_bytes) {
        err = "LoRA slab size overflow: " + lora_path;
        return false;
      }
      layout.emplace_back(name, total_bytes);
      total_bytes += e.n_bytes;
    }
    if (total_bytes == 0) {
      err = "LoRA file contains no tensor bytes: " + lora_path;
      return false;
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
      const auto* eb = itb->second.second;
      if (ea->n_dims != 2 || eb->n_dims != 2) return;
      if (ea->qtype != eb->qtype || (ea->qtype != 0 && ea->qtype != 1)) return;
      if (base == "token_embd.weight" && ea->qtype == 1) {
        std::fprintf(stderr, "[glimmer] Warning: skipping unsupported F16 token_embd LoRA pair\n");
        return;
      }
      const int rank_a = static_cast<int>(std::min(ea->dims[0], ea->dims[1]));
      const int rank_b = static_cast<int>(std::min(eb->dims[0], eb->dims[1]));
      if (rank_a <= 0 || rank_a != rank_b || rank_a > 128) return;
      dst_pair.d_a = ita->second.first;
      dst_pair.d_b = itb->second.first;
      dst_pair.rank = rank_a;
      dst_pair.is_f16 = (ea->qtype == 1);
      dst_pair.scale = user_scale * (adapter->alpha / static_cast<float>(rank_a));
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

    if (stream_) { (void)hipStreamSynchronize(stream_); }
    if (stream_ctx_) { (void)hipStreamSynchronize(stream_ctx_); ctx_inflight_ = false; }
    loras_.push_back(std::move(adapter));
    destroy_target_graphs();
    // Wave s11p65: Re-allocate batched scratch if LoRA-gated buffers were omitted
    if (batched_cap_ > 0 && (!d_bnorm_ || !d_blora_tmp_ || !d_bffn_gate_ || !d_bffn_up_)) {
      free_batched_scratch();
    }
    ++lora_epoch_;
    prefix_cache_.invalidate(lora_epoch_);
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

    if (embd_cpu_resident_ || !(use_q8_1_ && use_hip_graph_ && compute_logits)) {
      if (embd_cpu_resident_) {
        upload_cpu_embd_row(token_id, d_x_);
      } else {
        dispatch_embd_gpu(token_id, d_x_, H);
      }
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
      // Wave s11p62: Hoist dynamic global KV grow BEFORE HIP-Graph capture/launch so hipMalloc/hipFree
      // never executes inside hipStreamBeginCapture.
      if (use_q8_global_kv_ || use_q4_global_kv_) {
        const int needed_pos_end = pos + 1;
        if (needed_pos_end > static_cast<int>(glob_kv_cap_) && glob_kv_cap_ < max_ctx_) {
          uint32_t new_cap = glob_kv_cap_;
          while (new_cap < static_cast<uint32_t>(needed_pos_end) && new_cap < max_ctx_) {
            const uint32_t step = (new_cap < 65536U) ? new_cap : 65536U;
            new_cap = std::min<uint32_t>(max_ctx_, new_cap + step);
          }
          std::string grow_err;
          if (!alloc_or_grow_global_kv(new_cap, grow_err)) {
            std::fprintf(stderr, "ERROR: global KV grow failed: %s\n", grow_err.c_str());
          }
        }
      }
      auto emit_q8_1_body = [&](bool indirect) {
        if (indirect) {
          dispatch_embd_gpu_indirect(d_step_state_, d_x_, H);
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
        const bool need_norm_f32 = !loras_.empty() || !is_uniform_iq3xxs_q4k_ || any_unfused_kv_ || use_lmhead_w3_quant_;
        float* norm_f32_ptr = need_norm_f32 ? d_norm_ : nullptr;
        e2e_hip::launch_rmsnorm_q8_1(d_x_, layers_[0].attn_norm, norm_f32_ptr, d_xq8_, H, eps, stream_);

        for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
          const auto& lw = layers_[l];
          const bool is_global = GlimmerConfig::is_global_layer(l);
          const int is_swa = is_global ? 0 : 1;
          const int kv_slot = is_swa ? (pos % static_cast<int>(swa_layout_.ar)) : pos;

          if (is_uniform_iq3xxs_q4k_ || lw.qtype_q == 18U) {
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_q, d_xq8_, d_q_, Q, H, stream_);
          } else {
            dispatch_gemv_mixed_f32(lw.w_q, lw.qtype_q, d_norm_, d_q_, Q, H);
          }
          apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

          if (lw.can_fuse_kv()) {
            e2e_hip::launch_gemv_q8_0_q8_1_fused_kv(lw.w_k, lw.w_v, d_xq8_, d_k_, d_v_, KV, H, stream_);
          } else {
            dispatch_gemv_mixed_f32(lw.w_k, lw.qtype_k, d_norm_, d_k_, KV, H);
            dispatch_gemv_mixed_f32(lw.w_v, lw.qtype_v, d_norm_, d_v_, KV, H);
          }
          apply_lora_proj(l, 1, d_norm_, d_k_, H, KV);
          apply_lora_proj(l, 2, d_norm_, d_v_, H, KV);

          if (is_uniform_iq3xxs_q4k_ || lw.qtype_gate == 18U) {
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_gate, d_xq8_, d_gate_, Q, H, stream_);
          } else {
            dispatch_gemv_mixed_f32(lw.w_gate, lw.qtype_gate, d_norm_, d_gate_, Q, H);
          }
          apply_lora_proj(l, 3, d_norm_, d_gate_, H, Q);

          if (is_global && (use_q8_global_kv_ || use_q4_global_kv_)) {
            const int32_t* pos_ptr = indirect ? &d_step_state_->pos : nullptr;
            if (use_q4_global_kv_) {
              df2_hip::launch_qknorm_kvstore_q4_batched(
                  d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                  d_k_caches_q8_[l], d_v_caches_q8_[l], 1, pos,
                  static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
                  static_cast<int>(glob_kv_cap_), eps, stream_, pos_ptr);
              df2_hip::launch_gqa_attn_causal_gated_q4_batched(
                  d_q_, d_gate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                  d_attn_out_, nullptr, 1, pos, static_cast<int>(glob_kv_cap_), stream_, pos_ptr, d_q8_splitk_ws_);
            } else {
              df2_hip::launch_qknorm_kvstore_q8_batched(
                  d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                  d_k_caches_q8_[l], d_v_caches_q8_[l], 1, pos,
                  static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
                  static_cast<int>(glob_kv_cap_), eps, stream_, pos_ptr);
              df2_hip::launch_gqa_attn_causal_gated_q8_batched(
                  d_q_, d_gate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                  d_attn_out_, nullptr, 1, pos, static_cast<int>(glob_kv_cap_), stream_, pos_ptr, d_q8_splitk_ws_);
            }
          } else if (indirect) {
            e2e_hip::launch_qknorm_rope_kvstore_indirect(
                d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                d_k_caches_[l], d_v_caches_[l], d_step_state_,
                is_swa, static_cast<int>(swa_layout_.ar), cfg_.rope_theta_local, eps, stream_);
            e2e_hip::launch_gqa16_attn_gated_indirect(
                d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
                d_attn_out_, d_step_state_, is_swa, static_cast<int>(cfg_.swa_window), static_cast<int>(swa_layout_.ar), stream_);
          } else {
            e2e_hip::launch_qknorm_rope_kvstore(
                d_q_, d_k_, d_v_, lw.attn_q_norm, lw.attn_k_norm,
                d_k_caches_[l], d_v_caches_[l],
                pos, kv_slot, is_swa, cfg_.rope_theta_local, eps, stream_);
            e2e_hip::launch_gqa16_attn_gated(
                d_q_, d_gate_, d_k_caches_[l], d_v_caches_[l],
                d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), static_cast<int>(swa_layout_.ar), stream_);
          }

          e2e_hip::launch_quantize_f32_to_q8_1(d_attn_out_, d_xq8_, Q, stream_);
          if (is_uniform_iq3xxs_q4k_ || lw.qtype_o == 18U) {
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_o, d_xq8_, d_proj_out_, H, Q, stream_);
          } else {
            dispatch_gemv_mixed_f32(lw.w_o, lw.qtype_o, d_attn_out_, d_proj_out_, H, Q);
          }
          apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);

          e2e_hip::launch_post_norm_res_next_norm_q8_1(
              d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm,
              norm_f32_ptr, d_xq8_, H, cfg_.post_norm_eps, eps, stream_);

          if (!has_ffn_gate_up_lora(l) && lw.can_fuse_ffn_gu()) {
            e2e_hip::launch_gemv_iq3xxs_q8_1_fused_gate_up_silu(
                lw.w_ffn_gate, lw.w_ffn_up, d_xq8_, d_ffn_gate_, d_xq8_out_, I, H, stream_);
          } else {
            if (is_uniform_iq3xxs_q4k_ || lw.qtype_ffn_gate == 18U) {
              e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_gate, d_xq8_, d_ffn_gate_, I, H, stream_);
            } else {
              dispatch_gemv_mixed_f32(lw.w_ffn_gate, lw.qtype_ffn_gate, d_norm_, d_ffn_gate_, I, H);
            }
            apply_lora_proj(l, 5, d_norm_, d_ffn_gate_, H, I);
            if (is_uniform_iq3xxs_q4k_ || lw.qtype_ffn_up == 18U) {
              e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_up, d_xq8_, d_ffn_up_, I, H, stream_);
            } else {
              dispatch_gemv_mixed_f32(lw.w_ffn_up, lw.qtype_ffn_up, d_norm_, d_ffn_up_, I, H);
            }
            apply_lora_proj(l, 6, d_norm_, d_ffn_up_, H, I);
            e2e_hip::launch_silu_mul_inplace(d_ffn_gate_, d_ffn_up_, d_ffn_gate_, I, stream_);
            e2e_hip::launch_quantize_f32_to_q8_1(d_ffn_gate_, d_xq8_out_, I, stream_);
          }

          if (is_uniform_iq3xxs_q4k_ || lw.qtype_ffn_down == 18U) {
            e2e_hip::launch_gemv_iq3xxs_q8_1(lw.w_ffn_down, d_xq8_out_, d_proj_out_, H, I, stream_);
          } else {
            dispatch_gemv_mixed_f32(lw.w_ffn_down, lw.qtype_ffn_down, d_ffn_gate_, d_proj_out_, H, I);
          }
          apply_lora_proj(l, 7, d_ffn_gate_, d_proj_out_, I, H);

          const float* next_norm_w = (l + 1U < cfg_.num_layers) ? layers_[l + 1U].attn_norm : d_output_norm_;
          e2e_hip::launch_post_norm_res_next_norm_q8_1(
              d_x_, d_proj_out_, lw.post_ffw_norm, next_norm_w,
              norm_f32_ptr, d_xq8_, H, cfg_.post_norm_eps, eps, stream_);
        }

        if (compute_logits) {
          bool lm_ok = false;
          if (qtype_lm_head_ == 23U && d_xf16_ != nullptr) {
            e2e_hip::launch_f32_to_f16(d_norm_, d_xf16_, H, stream_);
            lm_ok = df2_hip::launch_gsq_rco_gemm_f16_wave32(
                23, d_lm_head_, d_xf16_, d_logits_, 1, V, H, stream_);
            if (lm_ok) {
              e2e_hip::launch_argmax_f32(d_logits_, V, d_argmax_id_, d_argmax_val_, stream_);
            }
          }
          if (!lm_ok && !try_lmhead_quant_argmax_single(d_norm_, V, H)) {
            e2e_hip::launch_lmhead_q4k_q8_1_softcap(
                d_lm_head_, d_xq8_, d_logits_, V, H,
                cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
            e2e_hip::launch_argmax_f32(d_logits_, V, d_argmax_id_, d_argmax_val_, stream_);
          }
        }
      };

      if (use_hip_graph_ && compute_logits &&
          is_in_capture_buckets(w5_capture_buckets_, 1u)) {
        const e2e_hip::StepStateDev st{token_id, pos};
        {
          const e2e_hip::StepStateDev* st_src = &st;
          if (h_step_state_pinned_) { *h_step_state_pinned_ = st; st_src = h_step_state_pinned_; }
          (void)hipMemcpyAsync(d_step_state_, st_src, sizeof(st), hipMemcpyHostToDevice, stream_);
        }
        if (decode_graph_exec_ == nullptr) {
          hipGraph_t g = nullptr;
          if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
            emit_q8_1_body(true);
            if (hipStreamEndCapture(stream_, &g) == hipSuccess && g != nullptr) {
              (void)graph_all_nodes_skippable(g);
              if (hipGraphInstantiate(&decode_graph_exec_, g, nullptr, nullptr, 0) != hipSuccess) {
                decode_graph_exec_ = nullptr;
              }
              (void)hipGraphDestroy(g);
            }
          }
        }
        if (decode_graph_exec_ != nullptr) {
          if (hipGraphLaunch(decode_graph_exec_, stream_) != hipSuccess) {
            emit_q8_1_body(true);
          }
        } else {
          emit_q8_1_body(true);
        }
        int32_t next_id = 0;
        int32_t* dst_argmax = h_verify_argmax_pinned_ ? &h_verify_argmax_pinned_[0] : &next_id;
        (void)hipMemcpyAsync(dst_argmax, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        (void)hipStreamSynchronize(stream_);
        return *dst_argmax;
      }

      emit_q8_1_body(false);
      if (!compute_logits) return -1;
      int32_t next_id = 0;
      int32_t* dst_argmax = h_verify_argmax_pinned_ ? &h_verify_argmax_pinned_[0] : &next_id;
      (void)hipMemcpyAsync(dst_argmax, d_argmax_id_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
      return *dst_argmax;
    }

    // Wave 3 RDNA3 fdot2 + 4 KiB FP16-LUT + Branchless XOR-Sign Path (default ON)
    if (use_fdot2_) {
      e2e_hip::launch_rmsnorm(d_x_, layers_[0].attn_norm, d_norm_, H, eps, stream_);
      e2e_hip::launch_f32_to_f16(d_norm_, d_xf16_, H, stream_);

      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = layers_[l];
        const bool is_global = GlimmerConfig::is_global_layer(l);
        const int is_swa = is_global ? 0 : 1;
        const int kv_slot = is_swa ? (pos % static_cast<int>(swa_layout_.ar)) : pos;

        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_q, d_xf16_, d_q_, Q, H, stream_);
        apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

        if (lw.can_fuse_kv()) {
          e2e_hip::launch_gemv_q8_0_fused_kv_f32(lw.w_k, lw.w_v, d_norm_, d_k_, d_v_, KV, H, stream_);
        } else {
          dispatch_gemv_mixed_f32(lw.w_k, lw.qtype_k, d_norm_, d_k_, KV, H);
          dispatch_gemv_mixed_f32(lw.w_v, lw.qtype_v, d_norm_, d_v_, KV, H);
        }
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
            d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), static_cast<int>(swa_layout_.ar), stream_);

        e2e_hip::launch_f32_to_f16(d_attn_out_, d_xf16_, Q, stream_);
        e2e_hip::launch_gemv_iq3xxs_fdot2(lw.w_o, d_xf16_, d_proj_out_, H, Q, stream_);
        apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);
        e2e_hip::launch_post_norm_res_next_norm_f16(
            d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm,
            d_norm_, d_xf16_, H, cfg_.post_norm_eps, eps, stream_);

        if (!has_ffn_gate_up_lora(l) && lw.can_fuse_ffn_gu()) {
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
      const int kv_slot = is_swa ? (pos % static_cast<int>(swa_layout_.ar)) : pos;

      e2e_hip::launch_gemv_iq3xxs(lw.w_q, d_norm_, d_q_, Q, H, stream_);
      apply_lora_proj(l, 0, d_norm_, d_q_, H, Q);

      if (lw.can_fuse_kv()) {
        e2e_hip::launch_gemv_q8_0_fused_kv_f32(lw.w_k, lw.w_v, d_norm_, d_k_, d_v_, KV, H, stream_);
      } else {
        dispatch_gemv_mixed_f32(lw.w_k, lw.qtype_k, d_norm_, d_k_, KV, H);
        dispatch_gemv_mixed_f32(lw.w_v, lw.qtype_v, d_norm_, d_v_, KV, H);
      }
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
          d_attn_out_, pos, is_swa, static_cast<int>(cfg_.swa_window), static_cast<int>(swa_layout_.ar), stream_);

      e2e_hip::launch_gemv_iq3xxs(lw.w_o, d_attn_out_, d_proj_out_, H, Q, stream_);
      apply_lora_proj(l, 4, d_attn_out_, d_proj_out_, Q, H);
      e2e_hip::launch_post_norm_res_next_norm_f32(
          d_x_, d_proj_out_, lw.post_attn_norm, lw.ffn_norm, d_norm_,
          H, cfg_.post_norm_eps, eps, stream_);

      if (!has_ffn_gate_up_lora(l) && lw.can_fuse_ffn_gu()) {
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

    if (embd_cpu_resident_) {
      upload_cpu_embd_row(token_id, d_x_);
    } else {
      dispatch_embd_gpu(token_id, d_x_, H);
    }
    std::vector<float> gpu_emb(H);
    (void)hipMemcpyAsync(gpu_emb.data(), d_x_, H * sizeof(float), hipMemcpyDeviceToHost, stream_);
    (void)hipStreamSynchronize(stream_);

    std::vector<float> cpu_emb(H, 0.0f);
    const auto& emb_e = gguf_.tensors.at("token_embd.weight");
    const strata::glimmer::embd::HostEmbdTable ref_tbl{
        gguf_.tensor_host_ptr(emb_e), emb_e.n_bytes, qtype_tok_embd_, cfg_.vocab_size, cfg_.hidden_size};
    (void)strata::glimmer::embd::lookup_embd_row(
        ref_tbl, token_id, std::span<float>(cpu_emb.data(), cpu_emb.size()));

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
    if (stream_) { (void)hipStreamSynchronize(stream_); }
    if (stream_ctx_) { (void)hipStreamSynchronize(stream_ctx_); }
    ctx_inflight_ = false;
    if (draft_graph_exec_) { (void)hipGraphExecDestroy(draft_graph_exec_); draft_graph_exec_ = nullptr; }
      if (draft_graph_exec_m8_) { (void)hipGraphExecDestroy(draft_graph_exec_m8_); draft_graph_exec_m8_ = nullptr; }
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
    // Wave s11p39: Validate GGUF metadata before allocating fixed-size DFlash-2 rings/scratch.
    if (df2_.num_layers <= 0 || df2_.num_layers > 64 ||
        df2_.block_size < 1 || df2_.block_size > 16 ||
        df2_.swa_window <= 0 || df2_.swa_window > (1 << 20)) {
      err = "invalid DFlash-2 metadata bounds (layers/block_size/swa_window)";
      return false;
    }
    df2_.kv_cap = df2_.swa_window + df2_.block_size;  // 2064 (Lean Thm 75)

    // Ported from upstream v0.2.38 (cfa9ebd3): official DFlash-2 GGUFs store selector weights in Q4_K/Q8_0
    // (or F16/F32) rather than BF16. Size the device slab for BF16 output and dequantize on load so get_u16()
    // never interprets raw quantized bytes as BF16.
    auto is_bf16_selector_tensor = [](const std::string& n) -> bool {
      return n == "selector_hidden.weight" ||
             n == "selector_predecessor.weight" ||
             n == "selector_successor.weight" ||
             n.find("_conv_proj.weight") != std::string::npos;
    };
    auto tensor_numel = [](const GgufTensorEntry& e) -> uint64_t {
      uint64_t ne = 1ULL;
      for (uint32_t d = 0; d < e.n_dims; ++d) ne *= e.dims[d];
      return ne;
    };

    size_t total_bytes = 0;
    std::vector<std::pair<std::string, size_t>> layout;
    layout.reserve(df.tensors.size());
    for (const auto& [name, e] : df.tensors) {
      total_bytes = (total_bytes + 255ULL) & ~255ULL;
      layout.emplace_back(name, total_bytes);
      if (is_bf16_selector_tensor(name) && e.qtype != 30U) {
        const uint64_t ne = tensor_numel(e);
        if (ne > (std::numeric_limits<size_t>::max() / sizeof(uint16_t))) {
          err = "DFlash-2 selector tensor element count overflow: " + name;
          return false;
        }
        total_bytes += static_cast<size_t>(ne) * sizeof(uint16_t);
      } else {
        total_bytes += e.n_bytes;
      }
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
      if (is_bf16_selector_tensor(name) && e.qtype != 30U) {
        const uint64_t ne = tensor_numel(e);
        const uint64_t cols = (e.n_dims >= 1 && e.dims[0] > 0ULL) ? e.dims[0] : ne;
        const uint64_t rows = (cols > 0ULL) ? (ne / cols) : 0ULL;
        const uint8_t* src = df.tensor_host_ptr(e);
        std::vector<uint16_t> bf16_buf(static_cast<size_t>(ne));
        if (e.qtype == 0U) {  // F32
          const auto* f32 = reinterpret_cast<const float*>(src);
          for (size_t idx = 0; idx < bf16_buf.size(); ++idx) {
            bf16_buf[idx] = strata::quant::fp32_to_bf16_rne(f32[idx]);
          }
        } else if (e.qtype == 1U) {  // F16
          const auto* f16 = reinterpret_cast<const uint16_t*>(src);
          for (size_t idx = 0; idx < bf16_buf.size(); ++idx) {
            bf16_buf[idx] = strata::quant::fp32_to_bf16_rne(strata::quant::fp16_to_fp32(f16[idx]));
          }
        } else if (e.qtype == 8U) {  // Q8_0
          if (cols % 32ULL != 0ULL) {
            err = "DFlash-2 Q8_0 selector cols not multiple of 32: " + name;
            df2_.release();
            return false;
          }
          std::vector<float> row_f32(static_cast<size_t>(cols));
          const size_t row_bytes = static_cast<size_t>((cols / 32ULL) * 34ULL);
          for (uint64_t r = 0; r < rows; ++r) {
            quant::dequantize_row_q8_0(src + static_cast<size_t>(r) * row_bytes, row_f32.data(), static_cast<int>(cols));
            for (uint64_t c = 0; c < cols; ++c) {
              bf16_buf[static_cast<size_t>(r * cols + c)] = strata::quant::fp32_to_bf16_rne(row_f32[static_cast<size_t>(c)]);
            }
          }
        } else if (e.qtype == 12U) {  // Q4_K
          if (cols % 256ULL != 0ULL) {
            err = "DFlash-2 Q4_K selector cols not multiple of 256: " + name;
            df2_.release();
            return false;
          }
          std::vector<float> row_f32(static_cast<size_t>(cols));
          const size_t row_bytes = static_cast<size_t>((cols / 256ULL) * 144ULL);
          for (uint64_t r = 0; r < rows; ++r) {
            quant::dequantize_row_q4_k(src + static_cast<size_t>(r) * row_bytes, row_f32.data(), static_cast<int>(cols));
            for (uint64_t c = 0; c < cols; ++c) {
              bf16_buf[static_cast<size_t>(r * cols + c)] = strata::quant::fp32_to_bf16_rne(row_f32[static_cast<size_t>(c)]);
            }
          }
        } else {
          err = "unsupported DFlash-2 selector qtype " + std::to_string(e.qtype) + " for " + name;
          df2_.release();
          return false;
        }
        if (hipMemcpy(dst, bf16_buf.data(), bf16_buf.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
          err = "hipMemcpy failed for dequantized DFlash-2 selector: " + name;
          df2_.release();
          return false;
        }
      } else {
        if (hipMemcpy(dst, df.tensor_host_ptr(e), e.n_bytes, hipMemcpyHostToDevice) != hipSuccess) {
          err = "hipMemcpy failed for DFlash-2 tensor: " + name;
          df2_.release();
          return false;
        }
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
    auto get_qt = [&](const std::string& n) -> uint32_t {
      auto it = df.tensors.find(n); return it == df.tensors.end() ? 12U : it->second.qtype;
    };

    df2_.d_fc = get_u8("fc.weight");
    df2_.qtype_fc = get_qt("fc.weight");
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
      lw.qtype_wq = get_qt(p + "attn_q.weight");
      lw.qtype_wk = get_qt(p + "attn_k.weight");
      lw.qtype_wv = get_qt(p + "attn_v.weight");
      lw.qtype_wo = get_qt(p + "attn_output.weight");
      lw.qtype_ffn_gate = get_qt(p + "ffn_gate.weight");
      lw.qtype_ffn_up = get_qt(p + "ffn_up.weight");
      lw.qtype_ffn_down = get_qt(p + "ffn_down.weight");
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
    auto af = [](auto*& p, size_t n) -> bool { return hipMalloc(&p, n * sizeof(*p)) == hipSuccess; };
    if (!af(df2_.d_toks, M) || !af(df2_.d_h, M * H) || !af(df2_.d_norm, M * H) ||
        !af(df2_.d_norm_f16, M * H) || !af(df2_.d_dyn, M * 1664ULL) || !af(df2_.d_conv_f16, M * H) ||
        !af(df2_.d_q, M * 4096ULL) || !af(df2_.d_k, GlimmerConfig::kMaxPrefillRows * 1024ULL) || !af(df2_.d_v, GlimmerConfig::kMaxPrefillRows * 1024ULL) ||
        !af(df2_.d_attn_f16, M * 4096ULL) || !af(df2_.d_proj, M * H) || !af(df2_.d_ffn_f16, M * I) ||
        !af(df2_.d_g_f32, GlimmerConfig::kMaxPrefillRows * H) || !af(df2_.d_g_f16, GlimmerConfig::kMaxPrefillRows * H) ||
        !af(df2_.d_sel_gate, (M - 1ULL) * 256ULL) ||
        !af(df2_.d_part_v, (M - 1ULL) * 64ULL * 16ULL) || !af(df2_.d_part_i, (M - 1ULL) * 64ULL * 16ULL) ||
        !af(df2_.d_top16_v, (M - 1ULL) * 16ULL) || !af(df2_.d_top16_i, (M - 1ULL) * 16ULL)) {
      err = "hipMalloc failed for DFlash-2 scratch";
      df2_.release();
      return false;
    }

    // Wave s11p65: Alias df2_.d_logits onto runner d_blogits_ (-11.56 MiB, strictly disjoint phases)
    if (d_blogits_ != nullptr && batched_cap_ >= static_cast<int>(M)) {
      df2_.d_logits = d_blogits_;
      df2_.logits_aliased = true;
    }
    df2_.loaded = true;
    if (batched_cap_ > 0 && d_btaps_f16_ == nullptr) { free_batched_scratch(); }
    prefix_cache_.invalidate(lora_epoch_);
    const char* rep_env = std::getenv("STRATA_GLIMMER_REPACK16");
    if (rep_env == nullptr || rep_env[0] != '0') {
      repack_weights_tile16_soa();
      if (!repacked16_) {
        err = "Tile16 repack failed";
        return false;
      }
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
    hipError_t rep_err = hipSuccess;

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
        const hipError_t ce = hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
        if (ce != hipSuccess && rep_err == hipSuccess) rep_err = ce;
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
        const hipError_t ce = hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
        if (ce != hipSuccess && rep_err == hipSuccess) rep_err = ce;
      }
    };

    auto repack_iq3s = [&](const uint8_t* w_const, int N, int K) {
      auto* w = const_cast<uint8_t*>(w_const);
      const size_t nb = static_cast<size_t>(K >> 8);
      const size_t row_bytes = nb * 110ULL;
      int chunk_rows = static_cast<int>(kTmpBytes / row_bytes) & ~15;
      if (chunk_rows < 16) chunk_rows = 16;
      for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int cur_n = std::min(chunk_rows, N - r0);
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t bytes = static_cast<size_t>(cur_n) * row_bytes;
        df2_hip::launch_repack_iq3s_tile16_soa(w + off, d_tmp, cur_n, K, stream_);
        const hipError_t ce = hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
        if (ce != hipSuccess && rep_err == hipSuccess) rep_err = ce;
      }
    };

    auto repack_q5k = [&](const uint8_t* w_const, int N, int K) {
      auto* w = const_cast<uint8_t*>(w_const);
      const size_t nb = static_cast<size_t>(K >> 8);
      const size_t row_bytes = nb * 176ULL;
      int chunk_rows = static_cast<int>(kTmpBytes / row_bytes) & ~15;
      if (chunk_rows < 16) chunk_rows = 16;
      for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int cur_n = std::min(chunk_rows, N - r0);
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t bytes = static_cast<size_t>(cur_n) * row_bytes;
        df2_hip::launch_repack_q5k_tile16_soa(w + off, d_tmp, cur_n, K, stream_);
        const hipError_t ce = hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
        if (ce != hipSuccess && rep_err == hipSuccess) rep_err = ce;
      }
    };

    auto repack_q6k = [&](const uint8_t* w_const, int N, int K) {
      auto* w = const_cast<uint8_t*>(w_const);
      const size_t nb = static_cast<size_t>(K >> 8);
      const size_t row_bytes = nb * 210ULL;
      int chunk_rows = static_cast<int>(kTmpBytes / row_bytes) & ~15;
      if (chunk_rows < 16) chunk_rows = 16;
      for (int r0 = 0; r0 < N; r0 += chunk_rows) {
        const int cur_n = std::min(chunk_rows, N - r0);
        const size_t off = static_cast<size_t>(r0) * row_bytes;
        const size_t bytes = static_cast<size_t>(cur_n) * row_bytes;
        df2_hip::launch_repack_q6k_tile16_soa(w + off, d_tmp, cur_n, K, stream_);
        const hipError_t ce = hipMemcpyAsync(w + off, d_tmp, bytes, hipMemcpyDeviceToDevice, stream_);
        if (ce != hipSuccess && rep_err == hipSuccess) rep_err = ce;
      }
    };

    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);

    // Wave s11p58 + s11p80 + s11p81 + s11p82: per-tensor Tile16 repack gate (IQ3_XXS=18, Q4_K=12, Q5_K=13, Q6_K=14, IQ3_S=21).
    auto repack_by_qtype = [&](const uint8_t* w, uint32_t qt, int N, int K) {
      if (qt == 18U) {
        repack_iq3(w, N, K);
      } else if (qt == 12U) {
        repack_q4k(w, N, K);
      } else if (qt == 13U) {
        repack_q5k(w, N, K);
      } else if (qt == 14U) {
        repack_q6k(w, N, K);
      } else if (qt == 21U) {
        repack_iq3s(w, N, K);
      }
    };
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      repack_by_qtype(lw.w_q, lw.qtype_q, Q, H);
      repack_by_qtype(lw.w_k, lw.qtype_k, KV, H);
      repack_by_qtype(lw.w_v, lw.qtype_v, KV, H);
      repack_by_qtype(lw.w_gate, lw.qtype_gate, Q, H);
      repack_by_qtype(lw.w_o, lw.qtype_o, H, Q);
      repack_by_qtype(lw.w_ffn_gate, lw.qtype_ffn_gate, I, H);
      repack_by_qtype(lw.w_ffn_up, lw.qtype_ffn_up, I, H);
      repack_by_qtype(lw.w_ffn_down, lw.qtype_ffn_down, H, I);
    }
    repack_by_qtype(d_lm_head_, qtype_lm_head_, V, H);

    if (df2_.loaded) {
      repack_by_qtype(df2_.d_fc, df2_.qtype_fc, H, 5 * H);
      for (int l = 0; l < df2_.num_layers; ++l) {
        const auto& lw = df2_.layers[static_cast<size_t>(l)];
        repack_by_qtype(lw.wq, lw.qtype_wq, 4096, H);
        repack_by_qtype(lw.wk, lw.qtype_wk, 1024, H);
        repack_by_qtype(lw.wv, lw.qtype_wv, 1024, H);
        repack_by_qtype(lw.wo, lw.qtype_wo, H, 4096);
        repack_by_qtype(lw.ffn_gate, lw.qtype_ffn_gate, I, H);
        repack_by_qtype(lw.ffn_up, lw.qtype_ffn_up, I, H);
        repack_by_qtype(lw.ffn_down, lw.qtype_ffn_down, H, I);
      }
    }

    const hipError_t se = hipStreamSynchronize(stream_);
    if (se != hipSuccess && rep_err == hipSuccess) rep_err = se;
    (void)hipFree(d_tmp);
    repacked16_ = (rep_err == hipSuccess);
    if (!repacked16_) return;
    auto t1 = std::chrono::steady_clock::now();
    const double rep_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::printf("[REPACK16] Tile-SOA 16-row repack complete in %.1f ms (0 B extra VRAM)\n", rep_ms);
  }

  bool ensure_batched_scratch(int max_m) {
    if (batched_cap_ >= max_m) return true;
    if (stream_) { (void)hipStreamSynchronize(stream_); }
    if (stream_ctx_) { (void)hipStreamSynchronize(stream_ctx_); }
    ctx_inflight_ = false;
    destroy_target_graphs();  // S11P42: avoid dangling graph pointers on scratch growth
    free_batched_scratch();
    const size_t M = static_cast<size_t>(max_m);
    const size_t H = cfg_.hidden_size;
    const size_t Q = static_cast<size_t>(cfg_.num_q_heads) * cfg_.head_dim;
    const size_t KV = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t V = cfg_.vocab_size;
    const size_t M_logits = std::min<size_t>(M, 16ULL);
    const size_t lm_tiles = (V + 31ULL) / 32ULL;
    const size_t kv_part_elems = static_cast<size_t>(df2_hip::kKvPairPartSplitK) * M_logits * KV;
    // Wave s11p65: Zero-loss VRAM scratch gating & disjoint-phase aliasing (-115.06 MiB @ M=512 uniform)
    const bool has_loras = !loras_.empty();
    const bool need_bnorm_f32 = has_loras || !is_uniform_iq3xxs_q4k_ || use_lmhead_w3_quant_;
    const bool need_ffn_gu = has_loras || !is_uniform_iq3xxs_q4k_;
    const bool need_blora_tmp = has_loras;
    const size_t attn_f32_elems = M * (3ULL * Q + 2ULL * KV);
    const bool alias_attn_into_ffn_gate = need_ffn_gu && (M * I >= attn_f32_elems);
    battn_f16_aliased_ = (I >= Q);
    auto af = [](auto*& p, size_t n) -> bool { return hipMalloc(&p, n * sizeof(*p)) == hipSuccess; };
    if (!af(d_btoks_, M) || !af(d_bx_, M * H) ||
        (need_bnorm_f32 && !af(d_bnorm_, M * H)) || !af(d_bnorm_f16_, M * H) ||
        !af(d_bk_part_, kv_part_elems) || !af(d_bv_part_, kv_part_elems) ||
        (!battn_f16_aliased_ && !af(d_battn_f16_, M * Q)) || !af(d_bproj_, M * H) ||
        (need_ffn_gu && (!af(d_bffn_gate_, M * I) || !af(d_bffn_up_, M * I))) ||
        (!alias_attn_into_ffn_gate && !af(d_battn_pool_, attn_f32_elems)) ||
        !af(d_bffn_f16_, M * I) ||
        !af(d_blogits_, M_logits * V) || !af(d_bargmax_, M_logits) ||
        !af(d_blm_part_v_, M_logits * lm_tiles) || !af(d_blm_part_i_, M_logits * lm_tiles) ||
        (need_blora_tmp && !af(d_blora_tmp_, M * runner_w2::kBloraTmpFloatsPerM)) ||
        (df2_.loaded && !af(d_btaps_f16_, M * 5ULL * H)) ||
        !af(d_bxq8_, M_logits * (std::max(H, I) / 32ULL) * 36ULL)) {
      free_batched_scratch();
      return false;
    }
    float* attn_base = alias_attn_into_ffn_gate ? d_bffn_gate_ : d_battn_pool_;
    d_bq_        = attn_base;
    d_bgate_     = attn_base + M * Q;
    d_battn_f32_ = attn_base + M * (2ULL * Q);
    d_bk_        = attn_base + M * (3ULL * Q);
    d_bv_        = attn_base + M * (3ULL * Q + KV);
    if (battn_f16_aliased_) {
      d_battn_f16_ = d_bffn_f16_;
    }
    if (df2_.loaded && M_logits >= static_cast<size_t>(df2_.block_size)) {
      df2_.d_logits = d_blogits_;
      df2_.logits_aliased = true;
    }
    blora_tmp_cap_floats_ = need_blora_tmp ? (M * runner_w2::kBloraTmpFloatsPerM) : 0ULL;
    if (use_iq3_i8_wmma_) {
      const size_t max_k = std::max(H, I);
      if (!af(d_bq8_i8_, M * max_k) ||
          !af(d_bq8_scale_, M * (max_k / 32ULL)) ||
          !af(d_bffn_q8_i8_, M * I) ||
          !af(d_bffn_q8_scale_, M * (I / 32ULL))) {
        free_batched_scratch();
        return false;
      }
    }
    if (use_ze_tree_ && !d_tree_depth_) {
      const size_t kTreeNodes = df2_tree::kMaxTreeNodes;  // 16
      if (!af(d_tree_depth_, kTreeNodes) ||
          !af(d_tree_masks_, kTreeNodes) ||
          !af(d_accepted_nodes_, kTreeNodes) ||
          !af(d_btaps_compact_f16_, kTreeNodes * 5ULL * H)) {
        free_batched_scratch();
        return false;
      }
      auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
      const size_t f16_bytes = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * 128ULL * sizeof(uint16_t));
      const size_t q8_bytes  = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * 136ULL);
      const size_t q4_bytes  = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * df2_hip::kKvQ4HeadBytes);
      const size_t quant_k_bytes = use_q4_global_kv_ ? q4_bytes : q8_bytes;
      const size_t quant_v_bytes = use_q4_global_kv_ ? q4_bytes : q8_bytes;
      const bool use_quant_global_kv = (use_q8_global_kv_ || use_q4_global_kv_);
      size_t total = 0;
      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const bool is_glob = GlimmerConfig::is_global_layer(l);
        total += (is_glob && use_quant_global_kv) ? (quant_k_bytes + quant_v_bytes) : (2ULL * f16_bytes);
      }
      if (hipMalloc(&d_tree_kv_slab_, total) != hipSuccess) {
        free_batched_scratch();
        return false;
      }
      tree_kv_slab_bytes_ = total;
      d_k_tree_f16_.assign(cfg_.num_layers, nullptr);
      d_v_tree_f16_.assign(cfg_.num_layers, nullptr);
      d_k_tree_q8_.assign(cfg_.num_layers, nullptr);
      d_v_tree_q8_.assign(cfg_.num_layers, nullptr);
      auto* u8 = static_cast<uint8_t*>(d_tree_kv_slab_);
      size_t off = 0;
      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const bool is_glob = GlimmerConfig::is_global_layer(l);
        if (is_glob && use_quant_global_kv) {
          d_k_tree_q8_[l] = u8 + off; off += quant_k_bytes;
          d_v_tree_q8_[l] = u8 + off; off += quant_v_bytes;
        } else {
          d_k_tree_f16_[l] = reinterpret_cast<uint16_t*>(u8 + off); off += f16_bytes;
          d_v_tree_f16_[l] = reinterpret_cast<uint16_t*>(u8 + off); off += f16_bytes;
        }
      }
    }
    batched_cap_ = max_m;
    return true;
  }

  void free_batched_scratch() {
    auto fp = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    fp(d_btoks_); fp(d_bx_); fp(d_bnorm_); fp(d_bnorm_f16_);
    // Aliased attention pointers are owned by d_bffn_gate_ or d_battn_pool_
    d_bq_ = nullptr; d_bk_ = nullptr; d_bv_ = nullptr;
    d_bgate_ = nullptr; d_battn_f32_ = nullptr;
    fp(d_battn_pool_);
    fp(d_bk_part_); fp(d_bv_part_);
    if (!battn_f16_aliased_) { fp(d_battn_f16_); } else { d_battn_f16_ = nullptr; }
    battn_f16_aliased_ = false;
    fp(d_bproj_);
    fp(d_bffn_gate_); fp(d_bffn_up_); fp(d_bffn_f16_);
    if (df2_.logits_aliased) { df2_.d_logits = nullptr; df2_.logits_aliased = false; }
    fp(d_blogits_); fp(d_bargmax_); fp(d_blm_part_v_); fp(d_blm_part_i_);
    fp(d_blora_tmp_); fp(d_btaps_f16_); fp(d_bxq8_);
    fp(d_bq8_i8_); fp(d_bq8_scale_);
    fp(d_bffn_q8_i8_); fp(d_bffn_q8_scale_);
    fp(d_tree_depth_); fp(d_tree_masks_); fp(d_accepted_nodes_);
    fp(d_btaps_compact_f16_); fp(d_tree_kv_slab_);
    blora_tmp_cap_floats_ = 0;
    tree_kv_slab_bytes_ = 0;
    d_k_tree_f16_.clear(); d_v_tree_f16_.clear();
    d_k_tree_q8_.clear(); d_v_tree_q8_.clear();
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

  void apply_loras_qkvg_batched(uint32_t layer_idx, const float* d_x,
                                float* d_q, float* d_k, float* d_v, float* d_gate,
                                int M, int H, int Q, int KV) {
    if (use_lora_packed_ && d_blora_tmp_ != nullptr) {
      const auto packed = runner_w2::build_packed_lora_qkvg(
          loras_.size(),
          [&](size_t a, int p) -> runner_w2::PackedLoraAdapterView {
            const auto& slot = loras_[a]->layers[layer_idx][static_cast<size_t>(p)];
            return {slot.d_a, slot.d_b, slot.rank, slot.is_f16, slot.scale};
          },
          M, H, Q, KV, d_q, d_k, d_v, d_gate, blora_tmp_cap_floats_);
      if (packed.status == runner_w2::PackedLoraBuildStatus::kNoActiveSlots) {
        return;
      }
      if (packed.status == runner_w2::PackedLoraBuildStatus::kPacked &&
          df2_hip::launch_lora_packed_group_gfx1101(
              packed.group, d_x, d_blora_tmp_, blora_tmp_cap_floats_, stream_)) {
        return;
      }
    }

    const bool can_shared_x = use_lora_shared_x_ && (M == 16) && (d_blora_tmp_ != nullptr);
    float* const d_ys[4] = {d_q, d_k, d_v, d_gate};
    const int out_dims[4] = {Q, KV, KV, Q};

    for (const auto& ad : loras_) {
      if (can_shared_x) {
        int active = 0;
        bool all_r16 = true;
        df2_hip::LoraQkvgSlotA slots[4]{};
        for (int s = 0; s < 4; ++s) {
          const auto& p = ad->layers[layer_idx][s];
          if (!p.d_a || !p.d_b) continue;
          if (p.rank <= 0 || p.rank > 16) { all_r16 = false; break; }
          slots[s] = {p.d_a, d_blora_tmp_ + static_cast<size_t>(s) * 16ULL * 16ULL,
                      p.rank, p.is_f16 ? 1 : 0};
          ++active;
        }
        if (all_r16 && active >= 2) {
          (void)hipMemsetAsync(d_blora_tmp_, 0, 4ULL * 16ULL * 16ULL * sizeof(float), stream_);
          df2_hip::launch_lora_qkvg_phase_a_shared_x_mixed(
              slots[0], slots[1], slots[2], slots[3], d_x, M, H, stream_);
          for (int s = 0; s < 4; ++s) {
            const auto& p = ad->layers[layer_idx][s];
            if (!p.d_a || !p.d_b) continue;
            if (p.is_f16) {
              df2_hip::launch_lora_phase_b_wmma_f16(
                  static_cast<const uint16_t*>(p.d_b), slots[s].d_tmp, d_ys[s],
                  out_dims[s], p.rank, p.scale, stream_);
            } else {
              df2_hip::launch_lora_phase_b_wmma_f32(
                  static_cast<const float*>(p.d_b), slots[s].d_tmp, d_ys[s],
                  out_dims[s], p.rank, p.scale, stream_);
            }
          }
          continue;
        }
      }
      for (int s = 0; s < 4; ++s) {
        const auto& p = ad->layers[layer_idx][s];
        if (!p.d_a || !p.d_b) continue;
        if (p.is_f16) {
          df2_hip::launch_lora_add_batched_f16(
              static_cast<const uint16_t*>(p.d_a), static_cast<const uint16_t*>(p.d_b),
              d_x, d_blora_tmp_, d_ys[s], M, H, out_dims[s], p.rank, p.scale, stream_);
        } else {
          df2_hip::launch_lora_add_batched_f32(
              static_cast<const float*>(p.d_a), static_cast<const float*>(p.d_b),
              d_x, d_blora_tmp_, d_ys[s], M, H, out_dims[s], p.rank, p.scale, stream_);
        }
      }
    }
  }

  // Batched target forward (M=1..256): used for BOTH DFlash-2 M=16 verify AND WMMA Prefill!
  void enqueue_forward_batched_body(int M, int start_pos, bool capture_df2_taps,
                                    bool logits_all, bool compute_last_logit,
                                    const int32_t* d_pos_ptr,
                                    int layer_begin = 0,
                                    int layer_end = -1,
                                    bool run_embed = true,
                                    bool stop_after_tap50 = false,
                                    bool skip_tap_at_begin = false,
                                    bool use_tree = false,
                                    bool dump_full_logits = false,
                                    const int32_t* h_tokens = nullptr) {
    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);
    const bool has_loras = !loras_.empty();

    if (run_embed) {
      if (embd_cpu_resident_) {
        std::vector<int32_t> htoks_buf;
        const int32_t* tok_ptr = h_tokens;
        if (tok_ptr == nullptr) {
          htoks_buf.resize(static_cast<size_t>(M));
          (void)hipMemcpyAsync(htoks_buf.data(), d_btoks_,
                               static_cast<size_t>(M) * sizeof(int32_t),
                               hipMemcpyDeviceToHost, stream_);
          (void)hipStreamSynchronize(stream_);
          tok_ptr = htoks_buf.data();
        }
        h_bx_embd_.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
        for (int m = 0; m < M; ++m) {
          const auto lk = strata::glimmer::embd::lookup_embd_row(
              h_tok_embd_tbl_, tok_ptr[static_cast<size_t>(m)],
              std::span<float>(h_bx_embd_.data() + static_cast<size_t>(m) * static_cast<size_t>(H),
                               static_cast<size_t>(H)));
          if (lk != strata::glimmer::embd::LookupStatus::kOk) {
            std::fill_n(h_bx_embd_.data() + static_cast<size_t>(m) * static_cast<size_t>(H),
                        static_cast<size_t>(H), 0.0f);
          }
        }
        (void)hipMemcpyAsync(d_bx_, h_bx_embd_.data(),
                             h_bx_embd_.size() * sizeof(float),
                             hipMemcpyHostToDevice, stream_);
      } else {
        dispatch_embd_gpu_batched(d_btoks_, d_bx_, M, H,
                                  /*apply_embd_norm=*/has_loras ? 0 : 1,
                                  GlimmerConfig::kPreNormEps, stream_);
      }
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
      } else if (embd_cpu_resident_) {
        // Match apply_embd_norm=1 of the Q4_K GPU embedding kernel (weightless RMSNorm).
        df2_hip::launch_rmsnorm_batched_f16(d_bx_, nullptr, d_bx_, nullptr, M, H,
                                            GlimmerConfig::kPreNormEps, stream_);
      }
    }

    static const bool s_sudot4_m16_env = []() {
      const char* e = std::getenv("STRATA_GLIMMER_M16_SUDOT4");
      return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    static const bool s_attn_fused_i8_epilogue = []() {
      const char* e = std::getenv("STRATA_GLIMMER_ATTN_FUSED_I8_EPILOGUE");
      return e != nullptr && e[0] == '1';
    }();
    const bool s_diag_enabled = (std::getenv("STRATA_GLIMMER_DIAG") != nullptr);
    static const bool s_iq3_i8_pf64_env = []() {
      const char* e = std::getenv("STRATA_GLIMMER_IQ3_I8_PF64");
      return e != nullptr && e[0] == '1';
    }();
    const bool i8_bufs_ok = (d_bq8_i8_ != nullptr && d_bq8_scale_ != nullptr &&
                             d_bffn_q8_i8_ != nullptr && d_bffn_q8_scale_ != nullptr);
    const bool use_sudot4_m16 = is_uniform_iq3xxs_q4k_ && (M <= 16) && s_sudot4_m16_env;
    const auto iq3_i8_policy = strata::glimmer::guard::resolve_iq3_i8_wmma_policy(
        iq3_i8_wmma_mode_,
        strata::glimmer::guard::Iq3I8WmmaRuntimeContext{
            repacked16_,
            use_sudot4_m16,
            i8_bufs_ok,
            (logits_all || !compute_last_logit),
            M,
        },
        strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
    const bool use_iq3_i8_pf64 = s_iq3_i8_pf64_env && use_iq3_i8_wmma_ && repacked16_ &&
                                 i8_bufs_ok && !use_sudot4_m16 && (M > 16) && is_uniform_iq3xxs_q4k_;
    const bool use_iq3_i8 = (is_uniform_iq3xxs_q4k_ && iq3_i8_policy.active) || use_iq3_i8_pf64;
    const bool use_iq3_i8_mixed = (!is_uniform_iq3xxs_q4k_) && iq3_i8_policy.active &&
                                  repacked16_ && i8_bufs_ok && (M <= 16);
    const bool need_f32_norm = has_loras || (!is_uniform_iq3xxs_q4k_ && (!repacked16_ || use_gsq_no_wmma_));

    const uint32_t l_end = (layer_end < 0)
        ? cfg_.num_layers
        : static_cast<uint32_t>(std::min(layer_end, static_cast<int>(cfg_.num_layers)));
    int tap_cursor = skip_tap_at_begin ? 5 : 0;
    for (uint32_t l = static_cast<uint32_t>(layer_begin); l < l_end; ++l) {
      const auto& lw = layers_[l];
      if (capture_df2_taps && tap_cursor < 5 && static_cast<int>(l) == df2_.target_layers[tap_cursor]) {
        df2_hip::launch_df2_pack_tap_f16(d_bx_, d_btaps_f16_, tap_cursor, M, H, stream_);
        ++tap_cursor;
        if (stop_after_tap50 && static_cast<int>(l) == df2_.target_layers[4]) {
          return;  // Layer 50 tap packed in d_btaps_f16_; caller records ev_tap_ready_
        }
      }

      const bool is_global = GlimmerConfig::is_global_layer(l);
      const int kv_cap = is_global ? static_cast<int>(glob_kv_cap_) : static_cast<int>(swa_layout_.batched);
      const bool has_ffn_gu_lora = has_loras && [&]() {
        for (const auto& ad : loras_) {
          if (ad->layers[l][5].d_a || ad->layers[l][6].d_a) return true;
        }
        return false;
      }();

      if (l == 0) {
        if (use_iq3_i8 || use_iq3_i8_mixed) {
          df2_hip::launch_rmsnorm_batched_f16_i8(
              d_bx_, lw.attn_norm, need_f32_norm ? d_bnorm_ : nullptr,
              d_bnorm_f16_, d_bq8_i8_, d_bq8_scale_,
              M, H, GlimmerConfig::kPreNormEps, stream_);
        } else {
          df2_hip::launch_rmsnorm_batched_f16(d_bx_, lw.attn_norm, need_f32_norm ? d_bnorm_ : nullptr,
                                              d_bnorm_f16_, M, H, GlimmerConfig::kPreNormEps, stream_);
        }
      }

      const bool tree_step = use_tree && (M <= static_cast<int>(df2_tree::kMaxTreeNodes)) &&
                             (d_tree_depth_ != nullptr) && (d_tree_masks_ != nullptr);
      const bool use_kv_part = (!has_loras) && lw.can_fuse_kv() && (M <= 16) && (KV <= 512) &&
                               (d_bk_part_ != nullptr) && (d_bv_part_ != nullptr);
      const bool can_kv_splitk4 = use_kv_splitk4_ && (!has_loras) && repacked16_ &&
                                  (M <= 16) && (KV <= 512) && ((H & 255) == 0);
      const bool use_k_part_q = !use_kv_part && can_kv_splitk4 && (d_bk_part_ != nullptr) &&
                                (lw.qtype_k == 12U || lw.qtype_k == 13U || lw.qtype_k == 14U);
      const bool use_v_part_q = !use_kv_part && can_kv_splitk4 && (d_bv_part_ != nullptr) &&
                                (lw.qtype_v == 12U || lw.qtype_v == 13U || lw.qtype_v == 14U);
      const bool k_part_active = use_kv_part || use_k_part_q;
      const bool v_part_active = use_kv_part || use_v_part_q;
      const bool use_attn_fused_i8 =
          s_attn_fused_i8_epilogue && use_iq3_i8 && !tree_step && !has_loras &&
          !runner_w2::verify_w2_enabled_host() &&
          (d_bq8_i8_ != nullptr && d_bq8_scale_ != nullptr);
      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bnorm_f16_, d_bxq8_, M, H, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_q, d_bxq8_, d_bq_, M, Q, H, stream_);
        if (use_kv_part) {
          df2_hip::launch_gemm_wmma_q8_0_kv_pair_part(
              lw.w_k, lw.w_v, d_bnorm_f16_, d_bk_part_, d_bv_part_, M, KV, H, stream_);
        } else {
          df2_hip::launch_gemm_wmma_q8_0_kv_pair(lw.w_k, lw.w_v, d_bnorm_f16_, d_bk_, d_bv_, M, KV, H, stream_);
        }
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_gate, d_bxq8_, d_bgate_, M, Q, H, stream_);
      } else {
        if (lw.can_fuse_qg()) {
          if (use_iq3_i8 || use_iq3_i8_mixed) {
            df2_hip::launch_gemm_wmma_iq3xxs_i8_pair(
                lw.w_q, lw.w_gate, d_bq8_i8_, d_bq8_scale_,
                d_bq_, d_bgate_, M, Q, H, stream_);
          } else {
            df2_hip::launch_gemm_wmma_iq3xxs_pair(lw.w_q, lw.w_gate, d_bnorm_f16_, d_bq_, d_bgate_, M, Q, H, stream_, repacked16_);
          }
        } else if (use_iq3_i8_mixed && lw.qtype_q == 21U && lw.qtype_gate == 21U) {
          df2_hip::launch_gemm_wmma_iq3s_i8_pair(
              lw.w_q, lw.w_gate, d_bq8_i8_, d_bq8_scale_,
              d_bq_, d_bgate_, M, Q, H, stream_);
        } else {
          if (use_iq3_i8_mixed && lw.qtype_q == 18U) {
            df2_hip::launch_gemm_wmma_iq3xxs_i8(lw.w_q, d_bq8_i8_, d_bq8_scale_, d_bq_, M, Q, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_q == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_q, d_bq8_i8_, d_bq8_scale_, d_bq_, M, Q, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_q, lw.qtype_q, d_bnorm_f16_, d_bnorm_, d_bq_, M, Q, H);
          }
          if (use_iq3_i8_mixed && lw.qtype_gate == 18U) {
            df2_hip::launch_gemm_wmma_iq3xxs_i8(lw.w_gate, d_bq8_i8_, d_bq8_scale_, d_bgate_, M, Q, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_gate == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_gate, d_bq8_i8_, d_bq8_scale_, d_bgate_, M, Q, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_gate, lw.qtype_gate, d_bnorm_f16_, d_bnorm_, d_bgate_, M, Q, H);
          }
        }
        if (lw.can_fuse_kv()) {
          if (use_kv_part) {
            df2_hip::launch_gemm_wmma_q8_0_kv_pair_part(
                lw.w_k, lw.w_v, d_bnorm_f16_, d_bk_part_, d_bv_part_, M, KV, H, stream_);
          } else {
            df2_hip::launch_gemm_wmma_q8_0_kv_pair(lw.w_k, lw.w_v, d_bnorm_f16_, d_bk_, d_bv_, M, KV, H, stream_);
          }
        } else if (use_iq3_i8_mixed && lw.qtype_k == 21U && lw.qtype_v == 21U) {
          df2_hip::launch_gemm_wmma_iq3s_i8_pair(
              lw.w_k, lw.w_v, d_bq8_i8_, d_bq8_scale_,
              d_bk_, d_bv_, M, KV, H, stream_);
        } else if (use_k_part_q && use_v_part_q) {
          (void)df2_hip::launch_gemm_wmma_tile16_f16_kv_pair_splitk_1wave(
              lw.qtype_k, lw.qtype_v, lw.w_k, lw.w_v, d_bnorm_f16_,
              d_bk_part_, d_bv_part_, M, KV, H, stream_);
        } else {
          if (use_k_part_q) {
            (void)df2_hip::launch_gemm_wmma_tile16_f16_splitk_1wave(
                lw.qtype_k, lw.w_k, d_bnorm_f16_, d_bk_part_, M, KV, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_k == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_k, d_bq8_i8_, d_bq8_scale_, d_bk_, M, KV, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_k, lw.qtype_k, d_bnorm_f16_, d_bnorm_, d_bk_, M, KV, H);
          }
          if (use_v_part_q) {
            (void)df2_hip::launch_gemm_wmma_tile16_f16_splitk_1wave(
                lw.qtype_v, lw.w_v, d_bnorm_f16_, d_bv_part_, M, KV, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_v == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_v, d_bq8_i8_, d_bq8_scale_, d_bv_, M, KV, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_v, lw.qtype_v, d_bnorm_f16_, d_bnorm_, d_bv_, M, KV, H);
          }
        }
      }
      if (has_loras) {
        apply_loras_qkvg_batched(l, d_bnorm_, d_bq_, d_bk_, d_bv_, d_bgate_, M, H, Q, KV);
      }

      bool attn_emitted_i8 = false;
      const int kv_part_stride =
          (k_part_active || v_part_active)
              ? static_cast<int>(static_cast<size_t>(M) * static_cast<size_t>(KV))
              : 0;
      const float* k_part_ptr = k_part_active ? d_bk_part_ : nullptr;
      const float* v_part_ptr = v_part_active ? d_bv_part_ : nullptr;
      if (is_global && use_q4_global_kv_) {
        if (tree_step) {
          df2_hip::launch_qknorm_tree_kvstore_q4_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_tree_q8_[l], d_v_tree_q8_[l], M,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
              /*tree_kv_base=*/0, GlimmerConfig::kPreNormEps, stream_,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);
          df2_hip::launch_gqa_attn_tree_gated_q4_batched(
              d_bq_, d_bgate_,
              d_k_caches_q8_[l], d_v_caches_q8_[l],
              d_k_tree_q8_[l], d_v_tree_q8_[l],
              d_tree_masks_,
              need_f32_norm ? d_battn_f32_ : nullptr, d_battn_f16_,
              M, start_pos, kv_cap, /*tree_kv_base=*/0, stream_, d_pos_ptr);
        } else {
          df2_hip::launch_qknorm_kvstore_q4_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_caches_q8_[l], d_v_caches_q8_[l], M, start_pos,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads), kv_cap,
              GlimmerConfig::kPreNormEps, stream_, d_pos_ptr,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);
          if (!s_diag_enabled &&
              M == df2_hip::kFlash2SplitKMaxM &&
              (d_pos_ptr != nullptr || (start_pos + M - 1) >= 4096) &&
              cfg_.vocab_size >= df2_hip::kFlash2SplitKMinLogitsF32 &&
              d_logits_ != nullptr) {
            df2_hip::launch_gqa_attn_flash2_q4_prefill_splitk(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                d_logits_, need_f32_norm ? d_battn_f32_ : nullptr,
                use_attn_fused_i8 ? nullptr : d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr,
                use_attn_fused_i8 ? d_bq8_i8_ : nullptr,
                use_attn_fused_i8 ? d_bq8_scale_ : nullptr,
                d_verify_splitk_tickets_);
            attn_emitted_i8 = use_attn_fused_i8;
          } else if (!s_diag_enabled && M >= 32) {
            df2_hip::launch_gqa_attn_flash2_q4_prefill(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                need_f32_norm ? d_battn_f32_ : nullptr,
                use_attn_fused_i8 ? nullptr : d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr,
                use_attn_fused_i8 ? d_bq8_i8_ : nullptr,
                use_attn_fused_i8 ? d_bq8_scale_ : nullptr);
            attn_emitted_i8 = use_attn_fused_i8;
          } else {
            const bool can_fuse_q4_attn = use_attn_fused_i8 && (M > 1) && (M < 16);
            df2_hip::launch_gqa_attn_causal_gated_q4_batched(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                need_f32_norm ? d_battn_f32_ : nullptr,
                can_fuse_q4_attn ? nullptr : d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr, d_q8_splitk_ws_,
                can_fuse_q4_attn ? d_bq8_i8_ : nullptr,
                can_fuse_q4_attn ? d_bq8_scale_ : nullptr);
            attn_emitted_i8 = can_fuse_q4_attn;
          }
        }
      } else if (is_global && use_q8_global_kv_) {
        if (tree_step) {
          df2_hip::launch_qknorm_tree_kvstore_q8_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_tree_q8_[l], d_v_tree_q8_[l], M,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
              /*tree_kv_base=*/0, GlimmerConfig::kPreNormEps, stream_,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);
          df2_hip::launch_gqa_attn_tree_gated_q8_batched(
              d_bq_, d_bgate_,
              d_k_caches_q8_[l], d_v_caches_q8_[l],
              d_k_tree_q8_[l], d_v_tree_q8_[l],
              d_tree_masks_,
              need_f32_norm ? d_battn_f32_ : nullptr, d_battn_f16_,
              M, start_pos, kv_cap, /*tree_kv_base=*/0, stream_, d_pos_ptr);
        } else {
          df2_hip::launch_qknorm_kvstore_q8_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_caches_q8_[l], d_v_caches_q8_[l], M, start_pos,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads), kv_cap,
              GlimmerConfig::kPreNormEps, stream_, d_pos_ptr,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);
          if (!s_diag_enabled &&
              M == df2_hip::kFlash2SplitKMaxM &&
              (d_pos_ptr != nullptr || (start_pos + M - 1) >= 4096) &&
              cfg_.vocab_size >= df2_hip::kFlash2SplitKMinLogitsF32 &&
              d_logits_ != nullptr) {
            df2_hip::launch_gqa_attn_flash2_q8_prefill_splitk(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                d_logits_, need_f32_norm ? d_battn_f32_ : nullptr,
                use_attn_fused_i8 ? nullptr : d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr,
                use_attn_fused_i8 ? d_bq8_i8_ : nullptr,
                use_attn_fused_i8 ? d_bq8_scale_ : nullptr,
                d_verify_splitk_tickets_);
            attn_emitted_i8 = use_attn_fused_i8;
          } else if (!s_diag_enabled && M >= 32) {
            // Wave s11p45 fix: route M>=32 (PF64) Global KV prefill to tiled FlashAttention-2 Q8_0
            df2_hip::launch_gqa_attn_flash2_q8_prefill(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                need_f32_norm ? d_battn_f32_ : nullptr, d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr);
            attn_emitted_i8 = false;
          } else {
            const bool can_fuse_q8_attn = use_attn_fused_i8 && (M > 1) && (M < 16);
            df2_hip::launch_gqa_attn_causal_gated_q8_batched(
                d_bq_, d_bgate_, d_k_caches_q8_[l], d_v_caches_q8_[l],
                need_f32_norm ? d_battn_f32_ : nullptr,
                can_fuse_q8_attn ? nullptr : d_battn_f16_,
                M, start_pos, kv_cap, stream_, d_pos_ptr, d_q8_splitk_ws_,
                can_fuse_q8_attn ? d_bq8_i8_ : nullptr,
                can_fuse_q8_attn ? d_bq8_scale_ : nullptr);
            attn_emitted_i8 = can_fuse_q8_attn;
          }
        }
      } else {
        if (tree_step) {
          df2_hip::launch_qknorm_rope_tree_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_tree_f16_[l], d_v_tree_f16_[l],
              d_tree_depth_, M, start_pos,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads),
              /*tree_kv_base=*/0, /*apply_rope=*/is_global ? 0 : 1, /*is_neox=*/0,
              cfg_.rope_theta_local, GlimmerConfig::kPreNormEps, stream_, d_pos_ptr,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);
          df2_hip::launch_gqa_attn_tree_gated_batched(
              d_bq_, d_bgate_,
              d_k_caches_[l], d_v_caches_[l],
              d_k_tree_f16_[l], d_v_tree_f16_[l],
              d_tree_depth_, d_tree_masks_,
              need_f32_norm ? d_battn_f32_ : nullptr, d_battn_f16_,
              M, start_pos, /*is_swa=*/is_global ? 0 : 1,
              static_cast<int>(cfg_.swa_window), kv_cap, /*tree_kv_base=*/0,
              stream_, d_pos_ptr);
        } else {
          df2_hip::launch_qknorm_rope_kvstore_batched(
              d_bq_, d_bk_, d_bv_, lw.attn_q_norm, lw.attn_k_norm,
              d_k_caches_[l], d_v_caches_[l], M, start_pos,
              static_cast<int>(cfg_.num_q_heads), static_cast<int>(cfg_.num_kv_heads), kv_cap,
              /*apply_rope=*/is_global ? 0 : 1, /*is_neox=*/0,
              cfg_.rope_theta_local, GlimmerConfig::kPreNormEps, stream_, d_pos_ptr,
              k_part_ptr,
              v_part_ptr,
              kv_part_stride);

          df2_hip::launch_gqa_attn_causal_gated_batched(
              d_bq_, d_bgate_, d_k_caches_[l], d_v_caches_[l],
              need_f32_norm ? d_battn_f32_ : nullptr,
              use_attn_fused_i8 ? nullptr : d_battn_f16_,
              M, start_pos, is_global ? 0 : 1, static_cast<int>(cfg_.swa_window), kv_cap, stream_,
              d_pos_ptr,
              use_attn_fused_i8 ? d_bq8_i8_ : nullptr,
              use_attn_fused_i8 ? d_bq8_scale_ : nullptr,
              d_logits_);
          attn_emitted_i8 = use_attn_fused_i8;
        }
      }

      if (use_iq3_i8 || (use_iq3_i8_mixed && (lw.qtype_o == 18U || lw.qtype_o == 21U))) {
        if (!attn_emitted_i8) {
          df2_hip::launch_quantize_f16_to_i8_packed(
              d_battn_f16_, d_bq8_i8_, d_bq8_scale_, M, Q, stream_);
        }
        if (lw.qtype_o == 21U) {
          df2_hip::launch_gemm_wmma_iq3s_i8(
              lw.w_o, d_bq8_i8_, d_bq8_scale_, d_bproj_, M, H, Q, stream_);
        } else {
          df2_hip::launch_gemm_wmma_iq3xxs_i8(
              lw.w_o, d_bq8_i8_, d_bq8_scale_, d_bproj_, M, H, Q, stream_);
        }
      } else if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_battn_f16_, d_bxq8_, M, Q, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_o, d_bxq8_, d_bproj_, M, H, Q, stream_);
      } else if (lw.qtype_o == 18U) {
        df2_hip::launch_gemm_wmma_iq3xxs(lw.w_o, d_battn_f16_, d_bproj_, M, H, Q, stream_, repacked16_);
      } else {
        dispatch_proj_batched_by_qtype(lw.w_o, lw.qtype_o, d_battn_f16_, d_battn_f32_,
                                       d_bproj_, M, H, Q);
      }
      if (has_loras) apply_loras_batched(l, 4, d_battn_f32_, d_bproj_, M, Q, H);

      if ((use_iq3_i8 && !has_ffn_gu_lora) || use_iq3_i8_mixed) {
        df2_hip::launch_post_norm_res_next_norm_batched_f16_i8(
            d_bx_, d_bproj_, lw.post_attn_norm, lw.ffn_norm,
            need_f32_norm ? d_bnorm_ : nullptr, use_iq3_i8_mixed ? d_bnorm_f16_ : nullptr,
            d_bq8_i8_, d_bq8_scale_,
            M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
      } else {
        df2_hip::launch_post_norm_res_next_norm_batched_f16(
            d_bx_, d_bproj_, lw.post_attn_norm, lw.ffn_norm,
            need_f32_norm ? d_bnorm_ : nullptr, d_bnorm_f16_,
            M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
      }

      if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bnorm_f16_, d_bxq8_, M, H, stream_);
      }
      const bool mixed_gu = guard::can_fuse_mixed_iq3_gu(
          use_mixed_iq3_gu_, use_iq3_i8_mixed, has_ffn_gu_lora,
          lw.qtype_ffn_gate, lw.qtype_ffn_up, lw.qtype_ffn_down, M, I, H);
      const bool can_fuse_iq3s_gu =
          (!has_ffn_gu_lora) && use_iq3_i8_mixed &&
          (lw.qtype_ffn_gate == 21U) && (lw.qtype_ffn_up == 21U);
      const bool down_is_i8 = use_iq3_i8 ||
          (use_iq3_i8_mixed && (lw.qtype_ffn_down == 18U || lw.qtype_ffn_down == 21U));
      if (mixed_gu || can_fuse_iq3s_gu) {
        df2_hip::launch_gemm_wmma_iq3s_i8_fused_gate_up_silu(
            lw.w_ffn_gate, lw.w_ffn_up, d_bq8_i8_, d_bq8_scale_,
            (mixed_gu ? has_loras : need_f32_norm) ? d_bffn_gate_ : nullptr,
            down_is_i8 ? nullptr : d_bffn_f16_,
            M, I, H, stream_,
            down_is_i8 ? d_bffn_q8_i8_ : nullptr,
            down_is_i8 ? d_bffn_q8_scale_ : nullptr, mixed_gu);
      } else if (has_ffn_gu_lora || !lw.can_fuse_ffn_gu()) {
        if (use_sudot4_m16) {
          df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_gate, d_bxq8_, d_bffn_gate_, M, I, H, stream_);
          df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_up, d_bxq8_, d_bffn_up_, M, I, H, stream_);
        } else if (lw.qtype_ffn_gate == 18U && lw.qtype_ffn_up == 18U) {
          df2_hip::launch_gemm_wmma_iq3xxs_pair(
              lw.w_ffn_gate, lw.w_ffn_up, d_bnorm_f16_, d_bffn_gate_, d_bffn_up_, M, I, H, stream_, repacked16_);
        } else {
          if (use_iq3_i8_mixed && lw.qtype_ffn_gate == 18U) {
            df2_hip::launch_gemm_wmma_iq3xxs_i8(lw.w_ffn_gate, d_bq8_i8_, d_bq8_scale_, d_bffn_gate_, M, I, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_ffn_gate == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_ffn_gate, d_bq8_i8_, d_bq8_scale_, d_bffn_gate_, M, I, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_ffn_gate, lw.qtype_ffn_gate, d_bnorm_f16_, d_bnorm_,
                                           d_bffn_gate_, M, I, H);
          }
          if (use_iq3_i8_mixed && lw.qtype_ffn_up == 18U) {
            df2_hip::launch_gemm_wmma_iq3xxs_i8(lw.w_ffn_up, d_bq8_i8_, d_bq8_scale_, d_bffn_up_, M, I, H, stream_);
          } else if (use_iq3_i8_mixed && lw.qtype_ffn_up == 21U) {
            df2_hip::launch_gemm_wmma_iq3s_i8(lw.w_ffn_up, d_bq8_i8_, d_bq8_scale_, d_bffn_up_, M, I, H, stream_);
          } else {
            dispatch_proj_batched_by_qtype(lw.w_ffn_up, lw.qtype_ffn_up, d_bnorm_f16_, d_bnorm_,
                                           d_bffn_up_, M, I, H);
          }
        }
        bool ffn_gu_packed_done = false;
        if (use_lora_packed_ && d_blora_tmp_ != nullptr) {
          const auto packed = runner_w2::build_packed_lora_ffn_gu(
              loras_.size(),
              [&](size_t a, int p) -> runner_w2::PackedLoraAdapterView {
                const auto& slot = loras_[a]->layers[l][static_cast<size_t>(5 + p)];
                return {slot.d_a, slot.d_b, slot.rank, slot.is_f16, slot.scale};
              },
              M, H, I, d_bffn_gate_, d_bffn_up_, blora_tmp_cap_floats_);
          if (packed.status == runner_w2::PackedLoraBuildStatus::kNoActiveSlots) {
            ffn_gu_packed_done = true;
          } else if (packed.status == runner_w2::PackedLoraBuildStatus::kPacked) {
            ffn_gu_packed_done = df2_hip::launch_lora_packed_group_gfx1101(
                packed.group, d_bnorm_, d_blora_tmp_, blora_tmp_cap_floats_, stream_);
          }
        }
        if (!ffn_gu_packed_done) {
          apply_loras_batched(l, 5, d_bnorm_, d_bffn_gate_, M, H, I);
          apply_loras_batched(l, 6, d_bnorm_, d_bffn_up_, M, H, I);
        }
        df2_hip::launch_silu_mul_batched_f16(d_bffn_gate_, d_bffn_up_, d_bffn_gate_, d_bffn_f16_, M * I, stream_);
      } else {
        if (use_iq3_i8 || use_iq3_i8_mixed) {
          df2_hip::launch_gemm_wmma_iq3xxs_i8_fused_gate_up_silu(
              lw.w_ffn_gate, lw.w_ffn_up, d_bq8_i8_, d_bq8_scale_,
              need_f32_norm ? d_bffn_gate_ : nullptr,
              down_is_i8 ? nullptr : d_bffn_f16_,
              M, I, H, stream_,
              down_is_i8 ? d_bffn_q8_i8_ : nullptr,
              down_is_i8 ? d_bffn_q8_scale_ : nullptr);
        } else if (use_sudot4_m16) {
          df2_hip::launch_gemm_sudot4_iq3xxs_fused_gu_silu_m16(
              lw.w_ffn_gate, lw.w_ffn_up, d_bxq8_,
              has_loras ? d_bffn_gate_ : nullptr, d_bffn_f16_, M, I, H, stream_);
        } else {
          df2_hip::launch_gemm_wmma_iq3xxs_fused_gate_up_silu(
              lw.w_ffn_gate, lw.w_ffn_up, d_bnorm_f16_,
              has_loras ? d_bffn_gate_ : nullptr, d_bffn_f16_, M, I, H, stream_, repacked16_);
        }
      }

      if (down_is_i8) {
        const bool gu_emitted_q8 =
            (!has_ffn_gu_lora) && (mixed_gu || can_fuse_iq3s_gu || lw.can_fuse_ffn_gu());
        const int8_t* down_q8 = gu_emitted_q8 ? d_bffn_q8_i8_ : d_bq8_i8_;
        const float* down_sc = gu_emitted_q8 ? d_bffn_q8_scale_ : d_bq8_scale_;
        if (!gu_emitted_q8) {
          df2_hip::launch_quantize_f16_to_i8_packed(
              d_bffn_f16_, d_bq8_i8_, d_bq8_scale_, M, I, stream_);
        }
        if (lw.qtype_ffn_down == 21U) {
          df2_hip::launch_gemm_wmma_iq3s_i8(
              lw.w_ffn_down, down_q8, down_sc, d_bproj_, M, H, I, stream_);
        } else {
          df2_hip::launch_gemm_wmma_iq3xxs_i8(
              lw.w_ffn_down, down_q8, down_sc, d_bproj_, M, H, I, stream_);
        }
      } else if (use_sudot4_m16) {
        df2_hip::launch_quantize_f16_to_q8_1_batched(d_bffn_f16_, d_bxq8_, M, I, stream_);
        df2_hip::launch_gemm_sudot4_iq3xxs_m16(lw.w_ffn_down, d_bxq8_, d_bproj_, M, H, I, stream_);
      } else if (lw.qtype_ffn_down == 18U) {
        df2_hip::launch_gemm_wmma_iq3xxs(lw.w_ffn_down, d_bffn_f16_, d_bproj_, M, H, I, stream_, repacked16_);
      } else {
        dispatch_proj_batched_by_qtype(lw.w_ffn_down, lw.qtype_ffn_down, d_bffn_f16_, d_bffn_gate_,
                                       d_bproj_, M, H, I);
      }
      if (has_loras) apply_loras_batched(l, 7, d_bffn_gate_, d_bproj_, M, I, H);

      if (l + 1 < cfg_.num_layers) {
        if (use_iq3_i8 || use_iq3_i8_mixed) {
          df2_hip::launch_post_norm_res_next_norm_batched_f16_i8(
              d_bx_, d_bproj_, lw.post_ffw_norm, layers_[l + 1].attn_norm,
              need_f32_norm ? d_bnorm_ : nullptr, d_bnorm_f16_,
              d_bq8_i8_, d_bq8_scale_,
              M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
        } else {
          df2_hip::launch_post_norm_res_next_norm_batched_f16(
              d_bx_, d_bproj_, lw.post_ffw_norm, layers_[l + 1].attn_norm,
              need_f32_norm ? d_bnorm_ : nullptr, d_bnorm_f16_,
              M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
        }
      } else if (logits_all) {
        // S11P42: fuse layer-51 post_ffw_norm + residual + final output_norm in one launch.
        df2_hip::launch_post_norm_res_next_norm_batched_f16(
            d_bx_, d_bproj_, lw.post_ffw_norm, d_output_norm_,
            use_lmhead_w3_quant_ ? d_bnorm_ : nullptr, d_bnorm_f16_,
            M, H, GlimmerConfig::kPostNormEps, GlimmerConfig::kPreNormEps, stream_);
      } else {
        df2_hip::launch_post_norm_add_residual_batched(
            d_bx_, d_bproj_, lw.post_ffw_norm, M, H, GlimmerConfig::kPostNormEps, stream_);
      }
    }

    if (logits_all) {
      if (dump_full_logits) {
        if (qtype_lm_head_ == 12U) {
          df2_hip::launch_gemm_wmma_q4k(
              d_lm_head_, d_bnorm_f16_, d_blogits_,
              M, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap,
              stream_, repacked16_);
        } else {
          dispatch_proj_batched_by_qtype(d_lm_head_, qtype_lm_head_, d_bnorm_f16_, d_bnorm_,
                                         d_blogits_, M, V, H);
        }
        df2_hip::launch_argmax_batched_f32(d_blogits_, M, V, d_bargmax_, stream_);
      } else {
        if (!try_lmhead_wmma_iq4xs(d_bnorm_f16_, M, V, H) &&
            !try_lmhead_quant_argmax_batched(d_bnorm_, M, V, H)) {
          df2_hip::launch_lmhead_wmma_q4k_argmax(
              d_lm_head_, d_bnorm_f16_, d_blogits_,
              d_blm_part_v_, d_blm_part_i_, d_bargmax_,
              M, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap,
              stream_, repacked16_);
        }
      }
    } else if (compute_last_logit) {
      df2_hip::launch_rmsnorm_batched_f16(d_bx_ + static_cast<size_t>(M - 1) * H,
                                          d_output_norm_,
                                          use_lmhead_w3_quant_ ? d_bnorm_ : nullptr,
                                          d_bnorm_f16_,
                                          1, H, GlimmerConfig::kPreNormEps, stream_);
      if (!try_lmhead_wmma_iq4xs(d_bnorm_f16_, 1, V, H) &&
          !try_lmhead_quant_argmax_batched(d_bnorm_, 1, V, H)) {
        df2_hip::launch_lmhead_wmma_q4k_argmax(
            d_lm_head_, d_bnorm_f16_, d_blogits_,
            d_blm_part_v_, d_blm_part_i_, d_bargmax_,
            1, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap,
            stream_, repacked16_);
      }
    }
  }

  bool forward_batched(const int32_t* tokens, int M, int start_pos,
                       bool capture_df2_taps, bool logits_all,
                       std::vector<int32_t>& out_argmax,
                       bool use_tree = false) {
    const int needed_pos_end = start_pos + M;
    if (needed_pos_end > static_cast<int>(glob_kv_cap_) && glob_kv_cap_ < max_ctx_) {
      uint32_t new_cap = glob_kv_cap_;
      while (new_cap < static_cast<uint32_t>(needed_pos_end) && new_cap < max_ctx_) {
        const uint32_t step = (new_cap < 65536U) ? new_cap : 65536U;
        new_cap = std::min<uint32_t>(max_ctx_, new_cap + step);
      }
      std::string grow_err;
      if (!alloc_or_grow_global_kv(new_cap, grow_err)) {
        std::fprintf(stderr, "ERROR: global KV grow failed: %s\n", grow_err.c_str());
        out_argmax.clear();
        return false;
      }
    }
    if (!ensure_batched_scratch(std::max(M, 16))) {
      std::fprintf(stderr, "ERROR: ensure_batched_scratch failed (M=%d)\n", M);
      out_argmax.clear();
      return false;
    }
    const void* btoks_src = tokens;
    if (h_block16_pinned_ && M <= 16) {
      std::memcpy(h_block16_pinned_, tokens, static_cast<size_t>(M) * sizeof(int32_t));
      btoks_src = h_block16_pinned_;
    }
    (void)hipMemcpyAsync(d_btoks_, btoks_src, static_cast<size_t>(M) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);

    const int tap50_layer = df2_.target_layers[4];
    const int pre_tap_end = std::min(tap50_layer + 1, static_cast<int>(cfg_.num_layers));
    const bool can_overlap_ctx = !use_tree && use_overlap_ctx_ && df2_.loaded &&
                                 capture_df2_taps && logits_all && (M == 16) &&
                                 (tap50_layer < static_cast<int>(cfg_.num_layers)) &&
                                 stream_ctx_ && ev_tap_ready_ && ev_ctx_done_;
    const bool dump_logits_active = logits_all && !dump_logits_path_.empty() &&
                                    (dump_logits_rounds_done_ < dump_logits_max_rounds_);
    const uint32_t spec_toks = capture_df2_taps ? static_cast<uint32_t>(M) : 0u;
    const uint32_t prefill_toks = capture_df2_taps ? 0u : static_cast<uint32_t>(M);
    const auto w5_slice = w5::MixedBatchSlicePlan::plan(
        capture_df2_taps ? 1u : 0u, spec_toks, prefill_toks,
        static_cast<uint32_t>(M),
        (df2_.block_size > 1) ? static_cast<uint32_t>(df2_.block_size - 1) : 0u,
        /*all_prefix_masks_true=*/!use_tree);
    const bool m_bucket_ok =
        is_in_capture_buckets(w5_capture_buckets_, static_cast<uint32_t>(M)) ||
        (df2_.loaded && M == df2_.block_size);
    const bool can_graph_m1 = !dump_logits_active && use_hip_graph_ && !capture_df2_taps &&
                              !use_tree && logits_all && (M == 1) && !embd_cpu_resident_;
    const bool can_graph = can_graph_m1 ||
                           (!dump_logits_active && use_hip_graph_ && capture_df2_taps && logits_all &&
                            m_bucket_ok && (M == 16 || (!use_tree && M == 8)) &&
                            (use_tree || w5_slice.use_zero_copy_spec_prefix));

    if (ctx_inflight_) {
      (void)hipStreamWaitEvent(stream_, ev_ctx_done_, 0);
      ctx_inflight_ = false;
    }
    if (can_overlap_ctx) {
      if (can_graph) {
        e2e_hip::StepStateDev st{0, start_pos};
        {
      const e2e_hip::StepStateDev* st_src = &st;
      if (h_step_state_pinned_) { *h_step_state_pinned_ = st; st_src = h_step_state_pinned_; }
      (void)hipMemcpyAsync(d_step_state_, st_src, sizeof(st), hipMemcpyHostToDevice, stream_);
    }
        if (!verify_pre_tap_graph_exec_) {
          hipGraph_t g1 = nullptr;
          if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
            enqueue_forward_batched_body(16, 0, true, false, false, &d_step_state_->pos,
                                         0, pre_tap_end, /*run_embed=*/true,
                                         /*stop_after_tap50=*/true, /*skip_tap_at_begin=*/false);
            if (hipStreamEndCapture(stream_, &g1) == hipSuccess && g1 != nullptr) {
              if (hipGraphInstantiate(&verify_pre_tap_graph_exec_, g1, nullptr, nullptr, 0) != hipSuccess) {
                verify_pre_tap_graph_exec_ = nullptr;
              }
              (void)hipGraphDestroy(g1);
            }
          }
        }
        if (!verify_post_tap_graph_exec_) {
          hipGraph_t g2 = nullptr;
          if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
            enqueue_forward_batched_body(16, 0, false, true, false, &d_step_state_->pos,
                                         tap50_layer, -1, /*run_embed=*/false,
                                         /*stop_after_tap50=*/false, /*skip_tap_at_begin=*/true);
            if (hipStreamEndCapture(stream_, &g2) == hipSuccess && g2 != nullptr) {
              if (hipGraphInstantiate(&verify_post_tap_graph_exec_, g2, nullptr, nullptr, 0) != hipSuccess) {
                verify_post_tap_graph_exec_ = nullptr;
              }
              (void)hipGraphDestroy(g2);
            }
          }
        }
        if (verify_pre_tap_graph_exec_ && verify_post_tap_graph_exec_) {
          if (hipGraphLaunch(verify_pre_tap_graph_exec_, stream_) != hipSuccess) {
            enqueue_forward_batched_body(16, start_pos, true, false, false, nullptr,
                                         0, pre_tap_end, true, true, false);
          }
          (void)hipEventRecord(ev_tap_ready_, stream_);
          (void)hipStreamWaitEvent(stream_ctx_, ev_tap_ready_, 0);
          df2_commit_context_on_stream(16, start_pos, 0, stream_ctx_);
          (void)hipEventRecord(ev_ctx_done_, stream_ctx_);
          ctx_inflight_ = true;
          if (hipGraphLaunch(verify_post_tap_graph_exec_, stream_) != hipSuccess) {
            enqueue_forward_batched_body(16, start_pos, false, true, false, nullptr,
                                         tap50_layer, -1, false, false, true);
          }
        } else {
          enqueue_forward_batched_body(16, start_pos, true, false, false, nullptr,
                                       0, pre_tap_end, true, true, false);
          (void)hipEventRecord(ev_tap_ready_, stream_);
          (void)hipStreamWaitEvent(stream_ctx_, ev_tap_ready_, 0);
          df2_commit_context_on_stream(16, start_pos, 0, stream_ctx_);
          (void)hipEventRecord(ev_ctx_done_, stream_ctx_);
          ctx_inflight_ = true;
          enqueue_forward_batched_body(16, start_pos, false, true, false, nullptr,
                                       tap50_layer, -1, false, false, true);
        }
      } else {
        enqueue_forward_batched_body(16, start_pos, true, false, false, nullptr,
                                     0, pre_tap_end, true, true, false);
        (void)hipEventRecord(ev_tap_ready_, stream_);
        (void)hipStreamWaitEvent(stream_ctx_, ev_tap_ready_, 0);
        df2_commit_context_on_stream(16, start_pos, 0, stream_ctx_);
        (void)hipEventRecord(ev_ctx_done_, stream_ctx_);
        ctx_inflight_ = true;
        enqueue_forward_batched_body(16, start_pos, false, true, false, nullptr,
                                     tap50_layer, -1, false, false, true, false,
                                     dump_logits_active);
      }
    } else if (can_graph) {
      e2e_hip::StepStateDev st{0, start_pos};
      {
      const e2e_hip::StepStateDev* st_src = &st;
      if (h_step_state_pinned_) { *h_step_state_pinned_ = st; st_src = h_step_state_pinned_; }
      (void)hipMemcpyAsync(d_step_state_, st_src, sizeof(st), hipMemcpyHostToDevice, stream_);
    }
      hipGraphExec_t& target_graph = use_tree
          ? verify_tree_graph_exec_
          : ((M == 1) ? verify_graph_exec_m1_
                      : ((M == 8) ? verify_graph_exec_m8_ : verify_graph_exec_));
      if (!target_graph) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
          enqueue_forward_batched_body(M, 0, capture_df2_taps, true, false, &d_step_state_->pos,
                                       0, -1, true, false, false, use_tree);
          if (hipStreamEndCapture(stream_, &graph) == hipSuccess && graph != nullptr) {
            (void)graph_all_nodes_skippable(graph);
            if (hipGraphInstantiate(&target_graph, graph, nullptr, nullptr, 0) != hipSuccess) {
              target_graph = nullptr;
            }
            (void)hipGraphDestroy(graph);
          }
        }
      }
      if (target_graph) {
        if (hipGraphLaunch(target_graph, stream_) != hipSuccess) {
          enqueue_forward_batched_body(M, start_pos, capture_df2_taps, logits_all, false, nullptr,
                                       0, -1, true, false, false, use_tree);
        }
      } else {
        enqueue_forward_batched_body(M, start_pos, capture_df2_taps, logits_all, false, nullptr,
                                     0, -1, true, false, false, use_tree);
      }
    } else {
      enqueue_forward_batched_body(M, start_pos, capture_df2_taps, logits_all, !out_argmax.empty(), nullptr,
                                   0, -1, true, false, false, use_tree, dump_logits_active, tokens);
    }

    if (logits_all) {
      const size_t copy_m = std::min<size_t>(static_cast<size_t>(M), 16ULL);
      out_argmax.resize(copy_m);
      if (h_verify_argmax_pinned_) {
        (void)hipMemcpyAsync(h_verify_argmax_pinned_, d_bargmax_, copy_m * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_);
        if (hipStreamSynchronize(stream_) != hipSuccess) return false;
        std::memcpy(out_argmax.data(), h_verify_argmax_pinned_, copy_m * sizeof(int32_t));
      } else {
        (void)hipMemcpyAsync(out_argmax.data(), d_bargmax_, copy_m * sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_);
        if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      }
      if (dump_logits_active) {
        const size_t V = cfg_.vocab_size;
        std::vector<float> h_logits(copy_m * V);
        if (hipMemcpy(h_logits.data(), d_blogits_, h_logits.size() * sizeof(float),
                      hipMemcpyDeviceToHost) == hipSuccess) {
          FILE* fp = std::fopen(dump_logits_path_.c_str(),
                                dump_logits_rows_written_ == 0 ? "wb" : "r+b");
          if (fp != nullptr) {
            const int32_t new_rows = dump_logits_rows_written_ + static_cast<int32_t>(copy_m);
            const int32_t hdr[2] = {static_cast<int32_t>(V), new_rows};
            std::fseek(fp, 0, SEEK_SET);
            (void)std::fwrite(hdr, sizeof(int32_t), 2, fp);
            std::fseek(fp, 0, SEEK_END);
            (void)std::fwrite(h_logits.data(), sizeof(float), h_logits.size(), fp);
            std::fclose(fp);
            dump_logits_rows_written_ = new_rows;
            ++dump_logits_rounds_done_;
          }
        }
      }
    } else if (!out_argmax.empty()) {
      if (h_verify_argmax_pinned_) {
        (void)hipMemcpyAsync(h_verify_argmax_pinned_, d_bargmax_, sizeof(int32_t),
                             hipMemcpyDeviceToHost, stream_);
        if (hipStreamSynchronize(stream_) != hipSuccess) return false;
        out_argmax[0] = h_verify_argmax_pinned_[0];
      } else {
        (void)hipMemcpyAsync(out_argmax.data(), d_bargmax_, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      }
    } else {
      const w5::PrefillHostLengthGuard pf_guard{true, true};
      if (!pf_guard.can_avoid_d2h_sync()) {
        if (hipStreamSynchronize(stream_) != hipSuccess) return false;
      }
    }
    return true;
  }

  // Commit L rows from d_btaps_f16_[row_offset .. row_offset+L-1] into DFlash-2 KV ring
  // Wave s11p39: Compute exact batched scratch footprint for chunk size M.
  [[nodiscard]] size_t estimate_batched_scratch_bytes(int max_m) const noexcept {
    const size_t M = static_cast<size_t>(std::max(max_m, 16));
    const size_t H = cfg_.hidden_size;
    const size_t Q = static_cast<size_t>(cfg_.num_q_heads) * cfg_.head_dim;
    const size_t KV = static_cast<size_t>(cfg_.num_kv_heads) * cfg_.head_dim;
    const size_t I = cfg_.intermediate_size;
    const size_t V = cfg_.vocab_size;
    const size_t M_logits = std::min<size_t>(M, 16ULL);
    const size_t lm_tiles = (V + 31ULL) / 32ULL;
    const bool has_loras = !loras_.empty();
    const bool need_bnorm_f32 = has_loras || !is_uniform_iq3xxs_q4k_ || use_lmhead_w3_quant_;
    const bool need_ffn_gu = has_loras || !is_uniform_iq3xxs_q4k_;
    const bool need_blora_tmp = has_loras;
    const size_t attn_f32_per_m = (3ULL * Q + 2ULL * KV) * sizeof(float);
    const size_t ffn_or_attn_f32_per_m = need_ffn_gu
        ? (2ULL * I * sizeof(float) + ((I >= (3ULL * Q + 2ULL * KV)) ? 0ULL : attn_f32_per_m))
        : attn_f32_per_m;
    const size_t attn_f16_per_m = (I >= Q) ? 0ULL : (Q * sizeof(uint16_t));
    const size_t lin =
        M * (sizeof(int32_t) +
             H * ((need_bnorm_f32 ? 2ULL : 1ULL) * sizeof(float) + sizeof(uint16_t) + sizeof(float)) +
             attn_f16_per_m +
             ffn_or_attn_f32_per_m +
             I * sizeof(uint16_t) +
             (need_blora_tmp ? (runner_w2::kBloraTmpFloatsPerM * sizeof(float)) : 0ULL) +
             (df2_.loaded ? (5ULL * H * sizeof(uint16_t)) : 0ULL));
    const size_t kv_part_bytes =
        2ULL * static_cast<size_t>(df2_hip::kKvPairPartSplitK) * M_logits * KV * sizeof(float);
    const size_t fixed_logits =
        M_logits * (V * sizeof(float) + sizeof(int32_t) +
                    lm_tiles * (sizeof(float) + sizeof(int32_t)) +
                    (std::max(H, I) / 32ULL) * 36ULL) +
        kv_part_bytes;
    size_t extra_bytes = 0ULL;
    if (use_iq3_i8_wmma_) {
      const size_t max_k = std::max(H, I);
      extra_bytes += M * (max_k * sizeof(int8_t) + (max_k / 32ULL) * sizeof(float) +
                          I * sizeof(int8_t) + (I / 32ULL) * sizeof(float));
    }
    if (use_ze_tree_) {
      const size_t kTreeNodes = df2_tree::kMaxTreeNodes;
      auto align256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
      const size_t f16_bytes = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * 128ULL * sizeof(uint16_t));
      const size_t q8_bytes = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * 136ULL);
      const size_t q4_bytes = align256(kTreeNodes * static_cast<size_t>(cfg_.num_kv_heads) * df2_hip::kKvQ4HeadBytes);
      const size_t quant_k_bytes = use_q4_global_kv_ ? q4_bytes : q8_bytes;
      const size_t quant_v_bytes = use_q4_global_kv_ ? q4_bytes : q8_bytes;
      const bool use_quant_global_kv = (use_q8_global_kv_ || use_q4_global_kv_);
      size_t tree_kv = 0ULL;
      for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const bool is_glob = GlimmerConfig::is_global_layer(l);
        tree_kv += (is_glob && use_quant_global_kv) ? (quant_k_bytes + quant_v_bytes) : (2ULL * f16_bytes);
      }
      extra_bytes += kTreeNodes * (sizeof(int32_t) + sizeof(uint16_t) + sizeof(int32_t) + 5ULL * H * sizeof(uint16_t)) +
                     tree_kv;
    }
    return lin + fixed_logits + extra_bytes;
  }

  // Wave s11p39: VRAM-headroom-aware prefill chunk selector (512 -> 256 -> 128 -> 64).
  // Env STRATA_GLIMMER_PREFILL_CHUNK: unset/"auto" selects dynamically; explicit int selects up to cap.
  [[nodiscard]] int select_prefill_chunk_sz(int remaining_tokens) const noexcept {
    constexpr int max_rows = GlimmerConfig::kMaxPrefillRows;
    int requested = max_rows;
    if (const char* ev = std::getenv("STRATA_GLIMMER_PREFILL_CHUNK")) {
      if (ev[0] != '\0' && std::strcmp(ev, "auto") != 0 && std::strcmp(ev, "AUTO") != 0) {
        const int parsed = std::atoi(ev);
        if (parsed >= 64) {
          requested = std::min(max_rows, (parsed / 64) * 64);
        } else if (parsed > 0) {
          return 64;
        }
      }
    }
    if (remaining_tokens <= 64) return 64;
    int prompt_cap = 64;
    if (remaining_tokens > 256) prompt_cap = max_rows;
    else if (remaining_tokens > 128) prompt_cap = 256;
    else prompt_cap = 128;
    const int upper = std::min(requested, prompt_cap);

    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return 64;
    constexpr size_t kSafetyFloorBytes = 512ULL * 1024ULL * 1024ULL;
    const size_t cur_bytes = (batched_cap_ > 0) ? estimate_batched_scratch_bytes(batched_cap_) : 0ULL;
    const size_t usable = (free_b + cur_bytes > kSafetyFloorBytes)
                              ? (free_b + cur_bytes - kSafetyFloorBytes)
                              : 0ULL;
    static constexpr int kLadder[4] = {max_rows, 256, 128, 64};
    for (int cand : kLadder) {
      if (cand <= upper && estimate_batched_scratch_bytes(cand) <= usable) {
        return cand;
      }
    }
    return 64;
  }

  // Wave s11p65: Optional hook for VisionPipeline RAM-loan eviction under W10 VRAM pressure.
  void attach_vision_pipeline(vision_pipeline::GlimmerVisionPipeline* vp,
                              vision_pipeline::IVisionEncoderBackend* backend) noexcept {
    vision_pipeline_ = vp;
    vision_gpu_backend_ = backend;
  }

  // Wave s11p39 + s11p65: Offload DFlash-2 (~1.48 GiB Q4_0) and idle Vision mmproj (~1.55 GiB)
  // to pinned host RAM during long prefill or when live VRAM drops below W10 reserve curve.
  void offload_df2_weights_for_prefill(int uncached_prompt_tokens, int total_tokens) {
    size_t live_free_b = 0ULL, live_total_b = 0ULL;
    bool low_vram = false;
    uint64_t reserve = 0;
    if (hipMemGetInfo(&live_free_b, &live_total_b) == hipSuccess && live_total_b > 0ULL) {
      const uint64_t total_mib = static_cast<uint64_t>(live_total_b >> 20);
      const uint64_t w10_reserve_b =
          w7_hotpath::compute_vram_reserve_mib_w10_via_w7(total_mib) * (1024ULL * 1024ULL);
      reserve = w10_reserve_b;
      low_vram = (live_free_b < reserve);
      if (vision_pipeline_ != nullptr && vision_gpu_backend_ != nullptr) {
        (void)vision_pipeline_->evict_if_idle_or_low_vram(
            vision_gpu_backend_, static_cast<uint64_t>(live_free_b),
            static_cast<uint64_t>(live_total_b), nullptr);
      }
    }
    if (!df2_.loaded || df2_.slab_offloaded || !df2_.d_slab || df2_.slab_bytes == 0) return;
    int min_tokens = df2_.swa_window + 2048;
    if (const char* ev = std::getenv("STRATA_GLIMMER_DF2_PREFILL_OFFLOAD_MIN")) {
      const int parsed = std::atoi(ev);
      if (parsed <= 0) return;
      min_tokens = parsed;
    } else if (uncached_prompt_tokens >= min_tokens &&
               static_cast<uint32_t>(total_tokens) <= glob_kv_cap_ &&
               strata::src_common::env_eq1("STRATA_GLIMMER_DF2_KEEP_IF_FITS")) {
      // Conservative display ceiling. A global KV growth may need two live slabs.
      const uint64_t cap = strata::memory::r22::read_env_vram_safe_cap_mib(true) * strata::common::kMiB;
      const auto scratch = estimate_batched_scratch_bytes(GlimmerConfig::kMaxPrefillRows);
      if (guard::can_keep_draft(live_total_b, live_free_b, cap, reserve, scratch)) {
        if (trace_rounds_) std::fprintf(stderr, "[prefill] retained draft bytes=%zu scratch=%zu\n",
                                        df2_.slab_bytes, scratch);
        return;
      }
    }
    if (uncached_prompt_tokens < min_tokens && !low_vram) return;
    if (ctx_inflight_) { (void)hipStreamSynchronize(stream_ctx_); ctx_inflight_ = false; }
    (void)hipStreamSynchronize(stream_);
    if (!df2_.h_slab_pinned) {
      if (hipHostMalloc(&df2_.h_slab_pinned, df2_.slab_bytes, hipHostMallocDefault) != hipSuccess) {
        df2_.h_slab_pinned = nullptr;
        return;
      }
      if (hipMemcpy(df2_.h_slab_pinned, df2_.d_slab, df2_.slab_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        (void)strata_glimmer_hip_free_host(df2_.h_slab_pinned);
        df2_.h_slab_pinned = nullptr;
        return;
      }
    }
    if (draft_graph_exec_) {
      (void)hipGraphExecDestroy(draft_graph_exec_);
      draft_graph_exec_ = nullptr;
    }
    if (draft_graph_exec_m8_) {
      (void)hipGraphExecDestroy(draft_graph_exec_m8_);
      draft_graph_exec_m8_ = nullptr;
    }
    df2_offloaded_old_base_ = static_cast<const uint8_t*>(df2_.d_slab);
    (void)hipFree(df2_.d_slab);
    if (trace_rounds_) std::fprintf(stderr, "[prefill] offloaded draft bytes=%zu\n", df2_.slab_bytes);
    df2_.slab_offloaded = true;
    df2_.d_slab = nullptr;
  }

  bool restore_df2_weights_from_ram() {
    if (!df2_.loaded || !df2_.slab_offloaded) return df2_.loaded && df2_.d_slab != nullptr;
    if (!df2_.h_slab_pinned) return false;
    if (batched_cap_ > 64) {
      if (stream_) (void)hipStreamSynchronize(stream_);
      destroy_target_graphs();
      free_batched_scratch();
    }
    size_t vram_free_b = 0U, vram_total_b = 0U;
    const size_t min_scratch_b = estimate_batched_scratch_bytes(64);
    if (hipMemGetInfo(&vram_free_b, &vram_total_b) == hipSuccess &&
        vram_free_b < df2_.slab_bytes + min_scratch_b + (64ULL << 20)) {
      return false;
    }
    void* new_slab = nullptr;
    if (hipMalloc(&new_slab, df2_.slab_bytes) != hipSuccess) {
      std::fprintf(stderr, "ERROR: hipMalloc failed restoring DFlash-2 weights (%zu MiB)\n",
                   df2_.slab_bytes / (1024 * 1024));
      return false;
    }
    if (hipMemcpyAsync(new_slab, df2_.h_slab_pinned, df2_.slab_bytes, hipMemcpyHostToDevice, stream_) != hipSuccess) {
      (void)hipFree(new_slab);
      return false;
    }
    df2_.rebind_slab_ptrs(df2_offloaded_old_base_, static_cast<const uint8_t*>(new_slab));
    df2_.d_slab = new_slab;
    df2_offloaded_old_base_ = nullptr;
    df2_.slab_offloaded = false;
    return true;
  }

  void df2_proj_by_qtype(const uint8_t* d_w, uint32_t qtype, const uint16_t* d_x_f16,
                         float* d_y_f32, int M, int N, int K, hipStream_t s) {
    if (qtype == 12U) {
      df2_hip::launch_gemm_wmma_q4k(d_w, d_x_f16, d_y_f32, M, N, K, 1.0f, 0.0f, s, repacked16_);
    } else if (qtype == 13U && repacked16_) {
      df2_hip::launch_gemm_wmma_q5k_tile16_f16(d_w, d_x_f16, d_y_f32, M, N, K, s);
    } else if (qtype == 14U && repacked16_) {
      df2_hip::launch_gemm_wmma_q6k_tile16_f16(d_w, d_x_f16, d_y_f32, M, N, K, s);
    } else {
      (void)df2_hip::launch_gsq_rco_gemm_f16_wave32(
          static_cast<int32_t>(qtype), d_w, d_x_f16, d_y_f32, M, N, K, s);
    }
  }

  void df2_commit_context_on_stream(int L, int start_pos, int tap_row_offset, hipStream_t s) {
    if (!df2_.loaded || df2_.slab_offloaded || !df2_.d_slab || !d_btaps_f16_ || L <= 0) return;
    if (L > 64) {
      for (int off = 0; off < L; off += 64) {
        const int chunk = std::min(64, L - off);
        df2_commit_context_on_stream(chunk, start_pos + off, tap_row_offset + off, s);
      }
      return;
    }
    const int H = static_cast<int>(cfg_.hidden_size);
    const uint16_t* taps_ptr = d_btaps_f16_ + static_cast<size_t>(tap_row_offset) * (5ULL * H);
    df2_proj_by_qtype(df2_.d_fc, df2_.qtype_fc, taps_ptr, df2_.d_g_f32, L, H, 5 * H, s);
    df2_hip::launch_rmsnorm_batched_f16(df2_.d_g_f32, df2_.d_enc_norm, nullptr, df2_.d_g_f16,
                                        L, H, df2_.eps, s);
    static const bool s_ctx_kv_batch5 = []() {
      const char* e = std::getenv("STRATA_GLIMMER_DF2_CTX_KV_BATCH5");
      return (e != nullptr && e[0] == '1');
    }();
    if (s_ctx_kv_batch5 && df2_.num_layers == 5 && (5 * L <= 320)) {
      const size_t layer_kv_stride = static_cast<size_t>(L) * 1024ULL;
      df2_hip::Df2KvInject5Args args{};
      for (int l = 0; l < 5; ++l) {
        const auto& lw = df2_.layers[static_cast<size_t>(l)];
        float* k_l = df2_.d_k + static_cast<size_t>(l) * layer_kv_stride;
        float* v_l = df2_.d_v + static_cast<size_t>(l) * layer_kv_stride;
        if (lw.qtype_wk == 12U && lw.qtype_wv == 12U) {
          df2_hip::launch_gemm_wmma_q4k_qkv_m16(
              nullptr, lw.wk, lw.wv, df2_.d_g_f16,
              nullptr, k_l, v_l, L, 0, 1024, 1024, H, s, repacked16_, /*use_bn4=*/false);
        } else {
          df2_proj_by_qtype(lw.wk, lw.qtype_wk, df2_.d_g_f16, k_l, L, 1024, H, s);
          df2_proj_by_qtype(lw.wv, lw.qtype_wv, df2_.d_g_f16, v_l, L, 1024, H, s);
        }
        args.k_in[l] = k_l;
        args.v_in[l] = v_l;
        args.k_norm[l] = lw.k_norm;
        args.k_ring[l] = df2_.d_k_ring[static_cast<size_t>(l)];
        args.v_ring[l] = df2_.d_v_ring[static_cast<size_t>(l)];
      }
      df2_hip::launch_df2_inject_kv_5layers(
          args, 5, L, start_pos, df2_.kv_cap, df2_.rope_theta, df2_.eps, s);
    } else {
      for (int l = 0; l < df2_.num_layers; ++l) {
        const auto& lw = df2_.layers[static_cast<size_t>(l)];
        if (lw.qtype_wk == 12U && lw.qtype_wv == 12U) {
          df2_hip::launch_gemm_wmma_q4k_qkv_m16(
              nullptr, lw.wk, lw.wv, df2_.d_g_f16,
              nullptr, df2_.d_k, df2_.d_v, L, 0, 1024, 1024, H, s, repacked16_, /*use_bn4=*/false);
        } else {
          df2_proj_by_qtype(lw.wk, lw.qtype_wk, df2_.d_g_f16, df2_.d_k, L, 1024, H, s);
          df2_proj_by_qtype(lw.wv, lw.qtype_wv, df2_.d_g_f16, df2_.d_v, L, 1024, H, s);
        }
        df2_hip::launch_df2_inject_kv(df2_.d_k, df2_.d_v, lw.k_norm,
                                      df2_.d_k_ring[static_cast<size_t>(l)],
                                      df2_.d_v_ring[static_cast<size_t>(l)],
                                      L, start_pos, df2_.kv_cap, df2_.rope_theta, df2_.eps, s);
      }
    }
  }

  void df2_commit_context(int L, int start_pos, int tap_row_offset = 0) {
    df2_commit_context_on_stream(L, start_pos, tap_row_offset, stream_);
  }

  void compact_tree_kv_accepted(int base_pos, int accepted_len) {
    if (accepted_len <= 0) return;
    const int n_kv_heads = static_cast<int>(cfg_.num_kv_heads);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const bool is_global = GlimmerConfig::is_global_layer(l);
      const int kv_cap = is_global ? static_cast<int>(glob_kv_cap_)
                                   : static_cast<int>(swa_layout_.batched);
      if (is_global && use_q4_global_kv_) {
        df2_hip::launch_tree_kv_compact_accepted_q4(
            d_k_caches_q8_[l], d_v_caches_q8_[l],
            d_k_tree_q8_[l], d_v_tree_q8_[l],
            d_accepted_nodes_, accepted_len,
            base_pos, n_kv_heads, kv_cap, /*tree_kv_base=*/0, stream_);
      } else if (is_global && use_q8_global_kv_) {
        df2_hip::launch_tree_kv_compact_accepted_q8(
            d_k_caches_q8_[l], d_v_caches_q8_[l],
            d_k_tree_q8_[l], d_v_tree_q8_[l],
            d_accepted_nodes_, accepted_len,
            base_pos, n_kv_heads, kv_cap, /*tree_kv_base=*/0, stream_);
      } else {
        df2_hip::launch_tree_kv_compact_accepted(
            d_k_caches_[l], d_v_caches_[l],
            d_k_tree_f16_[l], d_v_tree_f16_[l],
            d_accepted_nodes_, accepted_len,
            base_pos, n_kv_heads, /*is_swa=*/is_global ? 0 : 1,
            kv_cap, /*tree_kv_base=*/0, stream_);
      }
    }
  }

  void df2_commit_tree_context(const df2_tree::TreeVerifyResult& vr, int base_pos) {
    if (!df2_.loaded || !d_btaps_f16_ || !d_btaps_compact_f16_ || vr.accepted_len == 0) return;
    const size_t row_bytes = 5ULL * static_cast<size_t>(cfg_.hidden_size) * sizeof(uint16_t);
    const int L = static_cast<int>(vr.accepted_len);
    for (int i = 0; i < L; ++i) {
      const size_t src_node = static_cast<size_t>(vr.accepted_node_indices[static_cast<size_t>(i)]);
      (void)hipMemcpyAsync(
          reinterpret_cast<uint8_t*>(d_btaps_compact_f16_) + static_cast<size_t>(i) * row_bytes,
          reinterpret_cast<const uint8_t*>(d_btaps_f16_) + src_node * row_bytes,
          row_bytes, hipMemcpyDeviceToDevice, stream_);
    }
    std::swap(d_btaps_f16_, d_btaps_compact_f16_);
    df2_commit_context_on_stream(L, base_pos, 0, stream_);
    std::swap(d_btaps_f16_, d_btaps_compact_f16_);
  }

  bool try_build_ze_tree(int32_t anchor_tok,
                         const std::vector<int32_t>& block16,
                         df2_tree::TreeSpec16& out_tree) {
    if (!use_ze_tree_ || ze_tree_max_branches_ == 0 || !df2_.d_top16_v || !df2_.d_top16_i) {
      return false;
    }
    constexpr size_t kSlots = df2_tree::kNumDraftPositions;  // 15
    constexpr size_t kTopK = 16;
    std::array<float, kSlots * kTopK> h_vals{};
    std::array<int32_t, kSlots * kTopK> h_ids{};
    const hipError_t e1 = hipMemcpyAsync(h_vals.data(), df2_.d_top16_v, sizeof(h_vals),
                                         hipMemcpyDeviceToHost, stream_);
    const hipError_t e2 = hipMemcpyAsync(h_ids.data(), df2_.d_top16_i, sizeof(h_ids),
                                         hipMemcpyDeviceToHost, stream_);
    const hipError_t e3 = hipStreamSynchronize(stream_);
    if (e1 != hipSuccess || e2 != hipSuccess || e3 != hipSuccess) {
      std::fprintf(stderr, "[glimmer] WARN: try_build_ze_tree D2H copy/sync failed (%d/%d/%d); falling back to linear draft\n",
                   static_cast<int>(e1), static_cast<int>(e2), static_cast<int>(e3));
      return false;
    }

    int32_t top1[kSlots]{};
    int32_t top2[kSlots]{};
    float margin[kSlots]{};
    bool any_low_margin = false;
    for (size_t p = 0; p < kSlots; ++p) {
      top1[p] = (p + 1 < block16.size()) ? block16[p + 1] : h_ids[p * kTopK + 0];
      top2[p] = (h_ids[p * kTopK + 0] != top1[p]) ? h_ids[p * kTopK + 0] : h_ids[p * kTopK + 1];
      const float v_best = h_vals[p * kTopK + 0];
      const float v_alt  = (h_ids[p * kTopK + 0] != top1[p]) ? h_vals[p * kTopK + 0] : h_vals[p * kTopK + 1];
      if (top1[p] < 0 || top2[p] < 0 || !std::isfinite(v_best) || !std::isfinite(v_alt)) {
        margin[p] = ze_tree_margin_;
        continue;
      }
      margin[p] = std::max(0.0f, v_best - v_alt);
      if (margin[p] < ze_tree_margin_ && top2[p] != top1[p]) any_low_margin = true;
    }
    if (!any_low_margin) return false;
    out_tree = df2_tree::build_zero_entropy_tree16(
        anchor_tok, top1, top2, margin, ze_tree_margin_, ze_tree_max_branches_, true);
    if (!df2_tree::validate_tree_invariants(out_tree)) return false;
    for (uint32_t i = 1; i < out_tree.num_nodes; ++i) {
      if (out_tree.parent[i] != static_cast<uint8_t>(i - 1)) return true;
    }
    return false;
  }

  std::chrono::steady_clock::time_point verify_and_commit_ze_tree(
      const df2_tree::TreeSpec16& tree,
      int pos,
      std::vector<int32_t>& verify_argmax,
      df2_tree::TreeVerifyResult& out_vr,
      bool sync_after_commit = true) {
    out_vr = df2_tree::TreeVerifyResult{};
    if (!ensure_batched_scratch(df2_.block_size)) {
      return std::chrono::steady_clock::now();
    }
    std::array<int32_t, 16> h_depth{};
    for (uint32_t i = 0; i < df2_tree::kMaxTreeNodes; ++i) {
      h_depth[i] = static_cast<int32_t>(tree.depth[i]);
    }
    (void)hipMemcpyAsync(d_tree_depth_, h_depth.data(), sizeof(h_depth),
                         hipMemcpyHostToDevice, stream_);
    (void)hipMemcpyAsync(d_tree_masks_, tree.ancestor_mask.data(),
                         df2_tree::kMaxTreeNodes * sizeof(uint16_t),
                         hipMemcpyHostToDevice, stream_);
    const bool fb_ok = forward_batched(tree.tokens.data(), static_cast<int>(tree.num_nodes), pos,
                                       /*capture_taps=*/true, /*logits_all=*/true, verify_argmax,
                                       /*use_tree=*/true);
    const auto td2 = std::chrono::steady_clock::now();
    if (!fb_ok || verify_argmax.size() < tree.num_nodes) {
      if (stream_) (void)hipStreamSynchronize(stream_);
      return td2;
    }
    out_vr = df2_tree::verify_zero_entropy_tree16_greedy(tree, verify_argmax.data());
    const int L = static_cast<int>(out_vr.accepted_len);
    std::array<int32_t, 16> h_acc_nodes{};
    for (int i = 0; i < L; ++i) {
      h_acc_nodes[static_cast<size_t>(i)] =
          static_cast<int32_t>(out_vr.accepted_node_indices[static_cast<size_t>(i)]);
    }
    (void)hipMemcpyAsync(d_accepted_nodes_, h_acc_nodes.data(),
                         static_cast<size_t>(L) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);
    compact_tree_kv_accepted(pos, L);
    df2_commit_tree_context(out_vr, pos);
    if (sync_after_commit) {
      (void)hipStreamSynchronize(stream_);
    }
    return td2;
  }


  void enqueue_df2_draft_body(int ctx_len, int32_t anchor_tok,
                              const int32_t* d_ctx_ptr, const int32_t* d_anchor_ptr,
                              int active_m = 0) {
    const int M = (active_m > 0 && active_m <= df2_.block_size) ? active_m : df2_.block_size;
    const int H = static_cast<int>(cfg_.hidden_size);
    const int I = static_cast<int>(cfg_.intermediate_size);
    const int V = static_cast<int>(cfg_.vocab_size);

    // Wave s11p37: cache static DF2 env flags (0 dynamic toggles in tests).
    static const int apply_emb_norm = []() {
      const char* emb_env = std::getenv("STRATA_GLIMMER_DF2_EMBD_NORM");
      return (emb_env != nullptr && emb_env[0] == '1') ? 1 : 0;
    }();
    if (embd_cpu_resident_) {
      std::array<int32_t, 64> htoks_stack{};
      std::vector<int32_t> htoks_heap;
      int32_t* htoks_ptr = htoks_stack.data();
      if (static_cast<size_t>(M) > htoks_stack.size()) {
        htoks_heap.resize(static_cast<size_t>(M));
        htoks_ptr = htoks_heap.data();
      }
      (void)hipMemcpyAsync(htoks_ptr, df2_.d_toks,
                           static_cast<size_t>(M) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
      h_bx_embd_.resize(static_cast<size_t>(M) * static_cast<size_t>(H));
      const auto lk = strata::glimmer::embd::lookup_embd_batch(
          h_tok_embd_tbl_, std::span<const int32_t>(htoks_ptr, static_cast<size_t>(M)),
          std::span<float>(h_bx_embd_.data(), h_bx_embd_.size()));
      if (lk != strata::glimmer::embd::LookupStatus::kOk) {
        std::fill(h_bx_embd_.begin(), h_bx_embd_.end(), 0.0f);
      }
      (void)hipMemcpyAsync(df2_.d_h, h_bx_embd_.data(),
                           h_bx_embd_.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream_);
      if (apply_emb_norm) {
        df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, nullptr, df2_.d_h, nullptr,
                                            M, H, df2_.eps, stream_);
      }
    } else {
      dispatch_embd_gpu_batched(df2_.d_toks, df2_.d_h, M, H,
                                apply_emb_norm, df2_.eps, stream_);
    }

    static const int df2_neox = (std::getenv("STRATA_GLIMMER_DF2_ROPE_NORM") != nullptr) ? 0 : 1;
    bool attn_norm_ready = false;
    for (int l = 0; l < df2_.num_layers; ++l) {
      const auto& lw = df2_.layers[static_cast<size_t>(l)];
      if (!attn_norm_ready) {
        df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, lw.attn_norm, df2_.d_norm, df2_.d_norm_f16,
                                            M, H, df2_.eps, stream_);
      }
      attn_norm_ready = false;
      df2_hip::launch_gemm_wmma_bf16(lw.attn_conv_proj, df2_.d_norm_f16, df2_.d_dyn, M, 1664, H, stream_);
      df2_hip::launch_df2_conv(df2_.d_norm, df2_.d_dyn, lw.attn_conv_base,
                               nullptr, df2_.d_conv_f16, M, H, 0, stream_);

      if (lw.qtype_wq == 12U && lw.qtype_wk == 12U && lw.qtype_wv == 12U) {
        df2_hip::launch_gemm_wmma_q4k_qkv_m16(
            lw.wq, lw.wk, lw.wv, df2_.d_conv_f16, df2_.d_q, df2_.d_k, df2_.d_v,
            M, 4096, 1024, 1024, H, stream_, repacked16_);
      } else if (lw.qtype_wq == 12U && lw.qtype_wk == 12U) {
        df2_hip::launch_gemm_wmma_q4k_qkv_m16(
            lw.wq, lw.wk, nullptr, df2_.d_conv_f16, df2_.d_q, df2_.d_k, nullptr,
            M, 4096, 1024, 0, H, stream_, repacked16_);
        df2_proj_by_qtype(lw.wv, lw.qtype_wv, df2_.d_conv_f16, df2_.d_v, M, 1024, H, stream_);
      } else {
        df2_proj_by_qtype(lw.wq, lw.qtype_wq, df2_.d_conv_f16, df2_.d_q, M, 4096, H, stream_);
        df2_proj_by_qtype(lw.wk, lw.qtype_wk, df2_.d_conv_f16, df2_.d_k, M, 1024, H, stream_);
        df2_proj_by_qtype(lw.wv, lw.qtype_wv, df2_.d_conv_f16, df2_.d_v, M, 1024, H, stream_);
      }

      df2_hip::launch_qknorm_rope_kvstore_batched(
          df2_.d_q, df2_.d_k, df2_.d_v, lw.q_norm, lw.k_norm, nullptr, nullptr,
          M, ctx_len, 32, 8, df2_.kv_cap, /*apply_rope=*/1, /*is_neox=*/df2_neox,
          df2_.rope_theta, df2_.eps, stream_, d_ctx_ptr);

      df2_hip::launch_df2_bidir_attn_gqa4(
          df2_.d_q, df2_.d_k, df2_.d_v,
          df2_.d_k_ring[static_cast<size_t>(l)], df2_.d_v_ring[static_cast<size_t>(l)],
          df2_.d_attn_f16, M, ctx_len, df2_.swa_window, df2_.kv_cap, stream_, d_ctx_ptr,
          V * sizeof(float) >= df2_hip::kSplitScratchBytes ? d_logits_ : nullptr);

      df2_proj_by_qtype(lw.wo, lw.qtype_wo, df2_.d_attn_f16, df2_.d_proj, M, H, 4096, stream_);
      if (runner_w2::can_fuse_df2_conv_s1_res_rmsnorm(
              use_df2_draft_fuse_, M, H, df2_.d_proj, df2_.d_dyn, lw.attn_conv_base,
              df2_.d_h, lw.ffn_norm, df2_.d_norm, df2_.d_norm_f16)) {
        df2_hip::launch_df2_conv_s1_res_rmsnorm_f16(
            df2_.d_proj, df2_.d_dyn, lw.attn_conv_base, df2_.d_h,
            lw.ffn_norm, df2_.d_norm, df2_.d_norm_f16, M, H, df2_.eps, stream_);
      } else {
        df2_hip::launch_df2_conv(df2_.d_proj, df2_.d_dyn, lw.attn_conv_base,
                                 df2_.d_h, nullptr, M, H, 1, stream_);
        df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, lw.ffn_norm, df2_.d_norm, df2_.d_norm_f16,
                                            M, H, df2_.eps, stream_);
      }

      df2_hip::launch_gemm_wmma_bf16(lw.ffn_conv_proj, df2_.d_norm_f16, df2_.d_dyn, M, 1664, H, stream_);
      df2_hip::launch_df2_conv(df2_.d_norm, df2_.d_dyn, lw.ffn_conv_base,
                               nullptr, df2_.d_conv_f16, M, H, 0, stream_);

      df2_hip::launch_gemm_wmma_q4k_fused_gate_up_silu(
          lw.ffn_gate, lw.ffn_up, df2_.d_conv_f16, df2_.d_ffn_f16, M, I, H, stream_, repacked16_);
      df2_proj_by_qtype(lw.ffn_down, lw.qtype_ffn_down, df2_.d_ffn_f16, df2_.d_proj, M, H, I, stream_);

      const bool has_next_layer = (l + 1 < df2_.num_layers);
      const float* next_norm_w = has_next_layer
                                     ? df2_.layers[static_cast<size_t>(l + 1)].attn_norm
                                     : df2_.d_out_norm;
      float* next_norm_f32 = has_next_layer ? df2_.d_norm : nullptr;
      if (runner_w2::can_fuse_df2_conv_s1_res_rmsnorm(
              use_df2_draft_fuse_, M, H, df2_.d_proj, df2_.d_dyn, lw.ffn_conv_base,
              df2_.d_h, next_norm_w, next_norm_f32, df2_.d_norm_f16)) {
        df2_hip::launch_df2_conv_s1_res_rmsnorm_f16(
            df2_.d_proj, df2_.d_dyn, lw.ffn_conv_base, df2_.d_h,
            next_norm_w, next_norm_f32, df2_.d_norm_f16, M, H, df2_.eps, stream_);
        attn_norm_ready = true;
      } else {
        df2_hip::launch_df2_conv(df2_.d_proj, df2_.d_dyn, lw.ffn_conv_base,
                                 df2_.d_h, nullptr, M, H, 1, stream_);
      }
    }

    if (!attn_norm_ready) {
      df2_hip::launch_rmsnorm_batched_f16(df2_.d_h, df2_.d_out_norm, df2_.d_norm, df2_.d_norm_f16,
                                          M, H, df2_.eps, stream_);
    }

    const int M_slots = M - 1;  // 15 slots (indices 1..15)
    const uint16_t* slots_f16 = df2_.d_norm_f16 + H;
    static const int s_ls_mode = []() {
      const char* ls_env = std::getenv("STRATA_GLIMMER_DF2_LOGIT_SCALE");
      if (ls_env == nullptr || ls_env[0] == '0') return 0;
      return (ls_env[0] == '2') ? 2 : 1;
    }();
    const bool use_tgt_scale = (s_ls_mode != 0);
    const float lm_mult = use_tgt_scale ? cfg_.output_multiplier : 1.0f;
    const float lm_cap = (s_ls_mode == 1) ? cfg_.final_logit_softcap : 0.0f;
    static const int use_selector = []() {
      const char* sel_env = std::getenv("STRATA_GLIMMER_DF2_SELECTOR");
      return (sel_env == nullptr || sel_env[0] != '0') ? 1 : 0;
    }();
    if (df2_lmhead_fused_ == 2 && qtype_lm_head_ == 12U && !use_selector && lm_cap <= 0.0f) {
      df2_hip::launch_df2_lmhead_q4k_top2_and_select(
          d_lm_head_, slots_f16, df2_.d_logits, df2_.d_sel_gate,
          df2_.d_sel_pred, df2_.d_sel_succ, anchor_tok, M_slots, V, H,
          df2_.selector_rank, lm_mult, df2_.d_top16_v, df2_.d_top16_i,
          df2_.d_toks, use_selector, stream_, repacked16_, d_anchor_ptr);
    } else if (df2_lmhead_fused_ >= 1 && qtype_lm_head_ == 12U) {
      df2_hip::launch_gemm_wmma_q4k_direct_a(
          d_lm_head_, slots_f16, df2_.d_logits, M_slots, V, H, lm_mult, lm_cap, stream_, repacked16_);
      df2_hip::launch_gemm_wmma_bf16(df2_.d_sel_hidden, slots_f16, df2_.d_sel_gate,
                                     M_slots, df2_.selector_rank, H, stream_);
      df2_hip::launch_df2_topk16_and_select(
          df2_.d_logits, df2_.d_sel_gate, df2_.d_sel_pred, df2_.d_sel_succ,
          anchor_tok, M_slots, V, df2_.selector_rank,
          df2_.d_part_v, df2_.d_part_i, df2_.d_top16_v, df2_.d_top16_i,
          df2_.d_toks, use_selector, stream_, d_anchor_ptr);
    } else {
      if (qtype_lm_head_ == 12U) {
        df2_hip::launch_gemm_wmma_q4k(d_lm_head_, slots_f16, df2_.d_logits, M_slots, V, H, lm_mult, lm_cap, stream_, repacked16_);
      } else {
        dispatch_proj_batched_by_qtype(d_lm_head_, qtype_lm_head_, slots_f16, df2_.d_norm + H,
                                       df2_.d_logits, M_slots, V, H);
      }
      df2_hip::launch_gemm_wmma_bf16(df2_.d_sel_hidden, slots_f16, df2_.d_sel_gate,
                                     M_slots, df2_.selector_rank, H, stream_);
      df2_hip::launch_df2_topk16_and_select(
          df2_.d_logits, df2_.d_sel_gate, df2_.d_sel_pred, df2_.d_sel_succ,
          anchor_tok, M_slots, V, df2_.selector_rank,
          df2_.d_part_v, df2_.d_part_i, df2_.d_top16_v, df2_.d_top16_i,
          df2_.d_toks, use_selector, stream_, d_anchor_ptr);
    }
  }

  int commit_linear_round(HistoryProposal& history, const std::vector<int32_t>& block,
                          const std::vector<int32_t>& target, int pos) {
    const int count = history.commit(block, target);
    // Copy acceptance should not train the neural draft width controller.
    if (!history.copied()) adaptive_width_ctrl_.record_round(count, static_cast<int>(block.size()));
    if (!ctx_inflight_ && !w5_step_gate_.can_enqueue_continuing_immediately(false, false)) {
      df2_commit_context(count, pos, 0);
    }
    w5_step_gate_.advance();
    trace_commit(pos, block.size(), count, history.copied());
    return count;
  }

  void trace_commit(int pos, size_t width, int count, bool copied) const {
    if (trace_rounds_) {
      std::fprintf(stderr, "[verify] pos=%d width=%zu commit=%d history=%d\n",
                   pos, width, count, static_cast<int>(copied));
    }
  }

  // Run 5-layer non-causal DFlash-2 block-diffusion drafter -> 16-token block [anchor, d_1..d_15]
  void df2_draft_block(int32_t anchor_tok, int ctx_len, std::vector<int32_t>& out_block16,
                       int active_m = 0) {
    if (!df2_.loaded || df2_.slab_offloaded || !df2_.d_slab) {
      out_block16.assign(1, anchor_tok);
      return;
    }
    if (!df2_.d_logits && !ensure_batched_scratch(std::max(16, df2_.block_size))) {
      out_block16.assign(1, anchor_tok);
      return;
    }
    if (ctx_inflight_) {
      (void)hipStreamWaitEvent(stream_, ev_ctx_done_, 0);
      ctx_inflight_ = false;
    }
    const int M = (active_m > 0 && active_m <= df2_.block_size) ? active_m : df2_.block_size;
    std::array<int32_t, 16> inp_toks;
    inp_toks[0] = anchor_tok;
    for (int i = 1; i < M; ++i) inp_toks[static_cast<size_t>(i)] = df2_.mask_token_id;
    const void* df2_inp_src = inp_toks.data();
    if (h_block16_pinned_ && M <= 16) {
      std::memcpy(h_block16_pinned_, inp_toks.data(), static_cast<size_t>(M) * sizeof(int32_t));
      df2_inp_src = h_block16_pinned_;
    }
    (void)hipMemcpyAsync(df2_.d_toks, df2_inp_src, static_cast<size_t>(M) * sizeof(int32_t),
                         hipMemcpyHostToDevice, stream_);

    if (use_df2_draft_graph_) {
      e2e_hip::StepStateDev st{anchor_tok, ctx_len};
      {
      const e2e_hip::StepStateDev* st_src = &st;
      if (h_step_state_pinned_) { *h_step_state_pinned_ = st; st_src = h_step_state_pinned_; }
      (void)hipMemcpyAsync(d_step_state_, st_src, sizeof(st), hipMemcpyHostToDevice, stream_);
    }
      const bool draft_bucket_ok =
          is_in_capture_buckets(w5_capture_buckets_, static_cast<uint32_t>(M)) ||
          (M == df2_.block_size);
      hipGraphExec_t& dgraph = (M == 8) ? draft_graph_exec_m8_ : draft_graph_exec_;
      if (draft_bucket_ok && (M == 16 || M == 8) && !dgraph) {
        hipGraph_t graph = nullptr;
        if (hipStreamBeginCapture(stream_, hipStreamCaptureModeRelaxed) == hipSuccess) {
          enqueue_df2_draft_body(0, 0, &d_step_state_->pos, &d_step_state_->token_id, M);
          if (hipStreamEndCapture(stream_, &graph) == hipSuccess && graph != nullptr) {
            (void)graph_all_nodes_skippable(graph);
            if (hipGraphInstantiate(&dgraph, graph, nullptr, nullptr, 0) != hipSuccess) {
              dgraph = nullptr;
            }
            (void)hipGraphDestroy(graph);
          }
        }
      }
      if (draft_bucket_ok && (M == 16 || M == 8) && dgraph) {
        if (hipGraphLaunch(dgraph, stream_) != hipSuccess) {
          enqueue_df2_draft_body(ctx_len, anchor_tok, nullptr, nullptr, M);
        }
      } else {
        enqueue_df2_draft_body(ctx_len, anchor_tok, nullptr, nullptr, M);
      }
    } else {
      enqueue_df2_draft_body(ctx_len, anchor_tok, nullptr, nullptr, M);
    }

    out_block16.resize(static_cast<size_t>(M));
    const auto d2h_plan = w5::AsyncDraftD2HPlan::build(
        /*pin_memory_available=*/(h_block16_pinned_ != nullptr && M <= 16),
        /*has_non_chunked_req=*/true,
        /*has_dsa_indices=*/false);
    if (d2h_plan.copy_topk_index) {
      (void)hipMemcpyAsync(h_block16_pinned_, df2_.d_toks, static_cast<size_t>(M) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      if (d2h_plan.record_single_retire_event && ev_draft_retire_) {
        (void)hipEventRecord(ev_draft_retire_, stream_);
        (void)hipEventSynchronize(ev_draft_retire_);
      } else {
        (void)hipStreamSynchronize(stream_);
      }
      std::memcpy(out_block16.data(), h_block16_pinned_, static_cast<size_t>(M) * sizeof(int32_t));
    } else {
      (void)hipMemcpyAsync(out_block16.data(), df2_.d_toks, static_cast<size_t>(M) * sizeof(int32_t),
                           hipMemcpyDeviceToHost, stream_);
      (void)hipStreamSynchronize(stream_);
    }
  }

  void run_gsq_wmma_selftest() {
    struct Sample { const uint8_t* d = nullptr; int N = 0; int K = 0; };
    std::array<Sample, 64> samples{};
    auto add = [&](uint32_t qt, const uint8_t* d, int N, int K) {
      if (qt >= samples.size() || d == nullptr) return;
      if (qt == 8U || qt == 12U || qt == 18U || qt == 30U || qt == 0U || qt == 1U) return;
      if (samples[qt].d == nullptr) samples[qt] = Sample{d, N, K};
    };
    const int H = static_cast<int>(cfg_.hidden_size);
    const int Q = static_cast<int>(cfg_.num_q_heads * cfg_.head_dim);
    const int KV = static_cast<int>(cfg_.num_kv_heads * cfg_.head_dim);
    const int I = static_cast<int>(cfg_.intermediate_size);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
      const auto& lw = layers_[l];
      add(lw.qtype_q, lw.w_q, Q, H);
      add(lw.qtype_k, lw.w_k, KV, H);
      add(lw.qtype_v, lw.w_v, KV, H);
      add(lw.qtype_gate, lw.w_gate, Q, H);
      add(lw.qtype_o, lw.w_o, H, Q);
      add(lw.qtype_ffn_gate, lw.w_ffn_gate, I, H);
      add(lw.qtype_ffn_up, lw.w_ffn_up, I, H);
      add(lw.qtype_ffn_down, lw.w_ffn_down, H, I);
    }
    for (int qt = 0; qt < 64; ++qt) {
      const auto& sm = samples[static_cast<size_t>(qt)];
      if (!sm.d) continue;
      const auto type = static_cast<strata::glimmer::mckp::GgmlType>(qt);
      const size_t rb = strata::glimmer::mckp::row_bytes(type, static_cast<size_t>(sm.K));
      if (rb == 0) continue;
      const int n_test = std::min(sm.N, 16);
      const int K = sm.K;
      std::vector<uint8_t> hw(rb * static_cast<size_t>(n_test));
      (void)hipMemcpy(hw.data(), sm.d, hw.size(), hipMemcpyDeviceToHost);
      for (int M : {2, 16, 19, 40, 65}) {
        std::vector<uint16_t> xh(static_cast<size_t>(M) * static_cast<size_t>(K));
        std::vector<float> xf(xh.size());
        for (int m = 0; m < M; ++m)
          for (int k = 0; k < K; ++k) {
            const float v = std::sin(0.013f * static_cast<float>((k + 1) * (m + 2))) * 0.5f;
            const uint16_t bits = strata::glimmer::quant::fp32_to_fp16_safe(v);
            xh[static_cast<size_t>(m) * K + k] = bits;
            xf[static_cast<size_t>(m) * K + k] = strata::glimmer::quant::fp16_to_fp32_safe(bits);
          }
        uint16_t* dx = nullptr; float* dy = nullptr;
        if (hipMalloc(&dx, xh.size() * 2) != hipSuccess ||
            hipMalloc(&dy, static_cast<size_t>(M) * n_test * 4) != hipSuccess) {
          continue;
        }
        (void)hipMemcpy(dx, xh.data(), xh.size() * 2, hipMemcpyHostToDevice);
        const bool ok = df2_hip::launch_gsq_rco_gemm_f16_wave32(
            qt, sm.d, dx, dy, M, n_test, K, stream_);
        (void)hipStreamSynchronize(stream_);
        std::vector<float> gy(static_cast<size_t>(M) * n_test, 0.0f);
        (void)hipMemcpy(gy.data(), dy, gy.size() * 4, hipMemcpyDeviceToHost);
        double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int r = 0; r < n_test; ++r) {
          for (int m = 0; m < M; ++m) {
            float ref = 0.0f;
            (void)strata::glimmer::quant::vec_dot_quant_f32(
                type, hw.data() + static_cast<size_t>(r) * rb, rb,
                xf.data() + static_cast<size_t>(m) * K, static_cast<size_t>(K), ref);
            const float g = gy[static_cast<size_t>(m) * n_test + r];
            max_err = std::max(max_err, std::abs(static_cast<double>(ref) - g));
            dot += static_cast<double>(ref) * g; na += static_cast<double>(ref) * ref; nb += static_cast<double>(g) * g;
          }
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
        std::printf("[GSQWMMA] type=%d M=%d ok=%d max_err=%.3e cos=%.8f\n",
                    qt, M, ok ? 1 : 0, max_err, cos);
        if (M == 16) {
          float* dxf = nullptr; float* dys = nullptr;
          if (hipMalloc(&dxf, xf.size() * 4) == hipSuccess &&
              hipMalloc(&dys, static_cast<size_t>(M) * n_test * 4) == hipSuccess) {
            (void)hipMemcpy(dxf, xf.data(), xf.size() * 4, hipMemcpyHostToDevice);
            const bool oks = df2_hip::launch_gsq_rco_gemm_wave32(
                qt, sm.d, dxf, dys, M, n_test, K, stream_);
            (void)hipStreamSynchronize(stream_);
            std::vector<float> gys(static_cast<size_t>(M) * n_test, 0.0f);
            (void)hipMemcpy(gys.data(), dys, gys.size() * 4, hipMemcpyDeviceToHost);
            double smax = 0.0, sdot = 0.0, sna = 0.0, snb = 0.0, wmax = 0.0;
            for (int r = 0; r < n_test; ++r) {
              for (int m = 0; m < M; ++m) {
                float ref = 0.0f;
                (void)strata::glimmer::quant::vec_dot_quant_f32(
                    type, hw.data() + static_cast<size_t>(r) * rb, rb,
                    xf.data() + static_cast<size_t>(m) * K, static_cast<size_t>(K), ref);
                const float gs = gys[static_cast<size_t>(m) * n_test + r];
                const float gw = gy[static_cast<size_t>(m) * n_test + r];
                smax = std::max(smax, std::abs(static_cast<double>(ref) - gs));
                wmax = std::max(wmax, std::abs(static_cast<double>(gs) - gw));
                sdot += static_cast<double>(ref) * gs; sna += static_cast<double>(ref) * ref; snb += static_cast<double>(gs) * gs;
              }
            }
            const double scos = (sna > 0 && snb > 0) ? sdot / std::sqrt(sna * snb) : 0.0;
            std::printf("[GSQSCALAR] type=%d ok=%d max_err=%.3e cos=%.8f wmma_vs_scalar_max=%.3e\n",
                        qt, oks ? 1 : 0, smax, scos, wmax);
            (void)hipFree(dxf); (void)hipFree(dys);
          }
        }
        (void)hipFree(dx); (void)hipFree(dy);
      }
    }
  }

  // Wave s11p67: Shared chunked prefill loop (used by both generate_and_bench and generate_stream).
  bool run_prefill_chunks(
      const std::vector<int32_t>& prompt_ids,
      int start_off,
      int32_t& next_tok,
      const std::function<bool()>& on_prefill_keepalive,
      bool warn_restore_skip) {
    const int total_p = static_cast<int>(prompt_ids.size());
    offload_df2_weights_for_prefill(total_p - start_off, total_p);
    int chunk_sz = select_prefill_chunk_sz(total_p - start_off);
    const int df2_commit_start = std::max(0, total_p - df2_.swa_window);
    auto last_keepalive = std::chrono::steady_clock::now();
    for (int off = start_off; off < total_p; ) {
      if (on_prefill_keepalive) {
        const auto now_ka = std::chrono::steady_clock::now();
        if (std::chrono::duration_cast<std::chrono::seconds>(now_ka - last_keepalive).count() >= 5) {
          last_keepalive = now_ka;
          if (!on_prefill_keepalive()) return false;
        }
      }
      int cur_m = std::min(chunk_sz, total_p - off);
      bool need_taps = df2_.loaded && (off + cur_m > df2_commit_start);
      if (need_taps && df2_.slab_offloaded) {
        if (restore_df2_weights_from_ram()) {
          chunk_sz = select_prefill_chunk_sz(total_p - off);
          cur_m = std::min(chunk_sz, total_p - off);
        } else if (warn_restore_skip) {
          std::fprintf(stderr, "[glimmer] WARN: DFlash-2 VRAM restore skipped (insufficient headroom); falling back to AR decode\n");
        }
        need_taps = df2_.loaded && !df2_.slab_offloaded && (off + cur_m > df2_commit_start);
      }
      const bool last_chunk = (off + cur_m == total_p);
      std::vector<int32_t> argmax_out(last_chunk ? 1 : 0);
      if (!forward_batched(prompt_ids.data() + off, cur_m, off, need_taps, false, argmax_out)) {
        return false;
      }
      if (need_taps && !df2_.slab_offloaded && df2_.d_slab != nullptr) {
        const int c_beg = std::max(off, df2_commit_start);
        df2_commit_context(off + cur_m - c_beg, c_beg, c_beg - off);
      }
      if (last_chunk && !argmax_out.empty()) next_tok = argmax_out[0];
      off += cur_m;
    }
    return true;
  }

  // Raw scalar GEMV cannot read Tile16 weights. Keep CLI and streaming
  // on the same layout, including AR fallback after draft offload.
  bool prepare_generation_layout() {
    if (repacked16_) return true;
    if (repack_failed_) return false;
    bool required = false;
    if (!strata::src_common::env_eq1("STRATA_GLIMMER_GSQ_RCO_MIXED")) {
      for (const auto& lw : layers_) {
        for (auto qt : {lw.qtype_q, lw.qtype_k, lw.qtype_v, lw.qtype_gate, lw.qtype_o,
                        lw.qtype_ffn_gate, lw.qtype_ffn_up, lw.qtype_ffn_down}) {
          required |= guard::needs_mixed_projection_backend(qt);
        }
      }
    }
    constexpr auto flag = "STRATA_GLIMMER_REPACK16";
    if (!df2_.loaded && (std::getenv(flag) ? strata::src_common::env_eq1(flag) : required)) {
      repack_weights_tile16_soa();
      if (!repacked16_) {
        repack_failed_ = true;
        std::fprintf(stderr, "Error: target Tile16 repack failed, reload the model\n");
        return false;
      }
    } else if (required) {
      std::fprintf(stderr, "Error: mixed projections require STRATA_GLIMMER_REPACK16=1 "
                           "or an enabled mixed GEMM backend\n");
      return false;
    }
    return true;
  }

  bool forward_ar(int32_t token, int pos, int32_t& next) {
    if (!repacked16_) {
      next = forward_token(token, pos, true);
      return true;
    }
    // A width-one verify shares the fused final norm and optional logits dump.
    if (!forward_batched(&token, 1, pos, false, true, ar_argmax_)) return false;
    trace_commit(pos, 1, 1, false);
    next = ar_argmax_[0];
    return true;
  }

  bool generate_and_bench(const std::string& prompt, uint32_t max_new_tokens, bool show_text, bool direct_answer) {
    if (std::getenv("STRATA_GLIMMER_GSQ_WMMA_TEST") != nullptr) run_gsq_wmma_selftest();
    prefix_cache_.invalidate(lora_epoch_);
    std::vector<int32_t> prompt_ids;
    prompt_ids.push_back(GlimmerConfig::kBosTokenId);
    if (tokenizer_loaded_) {
      std::vector<int32_t> enc;
      if (tokenizer_.encode(prompt, enc, true)) {
        prompt_ids.insert(prompt_ids.end(), enc.begin(), enc.end());
      }
    }
    if (prompt_ids.size() == 1) {
      if (direct_answer) {
        std::cerr << "Error: unable to tokenize ATEM prompt\n";
        return false;
      }
      prompt_ids.push_back(954);  // "The"
    }
    const size_t max_p_bench = static_cast<size_t>(std::max(1, static_cast<int>(max_ctx_) - 32));
    if (prompt_ids.size() > max_p_bench) {
      if (direct_answer) {
        std::cerr << "Error: ATEM prompt exceeds available context. Increase --ctx.\n";
        return false;
      }
      prompt_ids.resize(max_p_bench);
    }

    if (show_text) {
      std::printf("  Prompt IDs (%zu):", prompt_ids.size());
      for (size_t i = 0; i < std::min<size_t>(prompt_ids.size(), 24); ++i) std::printf(" %d", prompt_ids[i]);
      if (prompt_ids.size() > 24) std::printf(" ...");
      std::printf("\n");
    }

    if (!prepare_generation_layout()) return false;
    const char* pf_env = std::getenv("STRATA_GLIMMER_WMMA_PREFILL");
    const bool use_wmma_pf = guard::use_batched_prefill(
        repacked16_, pf_env == nullptr || pf_env[0] != '0', df2_.loaded, prompt_ids.size());

    auto t_pf0 = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    if (use_wmma_pf) {
      if (!run_prefill_chunks(prompt_ids, 0, next_tok, nullptr, false)) {
        std::cerr << "Error: batched prefill failed\n";
        return false;
      }
    } else {
      for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const bool last = (i + 1 == prompt_ids.size());
        next_tok = forward_token(prompt_ids[i], static_cast<int>(i), last);
      }
    }
    if (hipStreamSynchronize(stream_) != hipSuccess) return false;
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
    int64_t history_rounds = 0;
    double df2_draft_ms = 0.0, df2_verify_ms = 0.0, df2_ctx_ms = 0.0;

    if (df2_.loaded && !df2_.slab_offloaded && df2_.d_slab != nullptr) {
      adaptive_width_ctrl_.reset();
      HistoryProposal history(use_history_, prompt_ids, next_tok);
      bool verify_ok = true;
      w5_step_gate_ = w5::DualEventStepGate{};
      std::vector<int32_t> block16;
      std::vector<int32_t> verify_argmax;
      while (gen_ids.size() < max_new_tokens && pos + df2_.block_size < static_cast<int>(max_ctx_)) {
        if (next_tok == GlimmerConfig::kEosTokenId || next_tok == GlimmerConfig::kEotTokenId) break;
        const int active_m = adaptive_width_ctrl_.current_width(df2_.block_size);
        auto td0 = std::chrono::steady_clock::now();
        if (!history.propose(active_m, block16)) df2_draft_block(next_tok, pos, block16, active_m);
        auto td1 = std::chrono::steady_clock::now();
        df2_tree::TreeSpec16 tree{};
        const bool tree_active = try_build_ze_tree(next_tok, block16, tree);
        if (tree_active) {
          df2_tree::TreeVerifyResult vr{};
          const auto td2 = verify_and_commit_ze_tree(tree, pos, verify_argmax, vr, /*sync_after_commit=*/true);
          const int L = static_cast<int>(vr.accepted_len);
          if (L <= 0) { verify_ok = false; break; }
          auto td3 = std::chrono::steady_clock::now();

          df2_draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();
          df2_verify_ms += std::chrono::duration<double, std::milli>(td2 - td1).count();
          df2_ctx_ms += std::chrono::duration<double, std::milli>(td3 - td2).count();
          ++df2_rounds;

          bool hit_eos = false;
          for (int k = 0; k < L && gen_ids.size() < max_new_tokens; ++k) {
            const int32_t tok = vr.accepted_tokens[static_cast<size_t>(k)];
            gen_ids.push_back(tok);
            next_tok = tok;
            if (tok == GlimmerConfig::kEosTokenId || tok == GlimmerConfig::kEotTokenId) {
              hit_eos = true;
              break;
            }
          }
          pos += L;
          if (hit_eos) break;
        } else {
          if (block16.size() != static_cast<size_t>(active_m) ||
              !forward_batched(block16.data(), active_m, pos, /*capture_taps=*/true,
                               /*logits_all=*/true, verify_argmax, /*use_tree=*/false) ||
              verify_argmax.size() < static_cast<size_t>(active_m)) {
            verify_ok = false;
            break;
          }
          auto td2 = std::chrono::steady_clock::now();

          const int L = commit_linear_round(history, block16, verify_argmax, pos);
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
      }
      history_rounds = history.copy_rounds();
      if (ctx_inflight_) {
        if (hipStreamSynchronize(stream_ctx_) != hipSuccess) verify_ok = false;
        ctx_inflight_ = false;
      }
      if (!verify_ok) {
        std::cerr << "Error: incomplete speculative verification\n";
        return false;
      }
    } else {
      for (uint32_t step = 1; step < max_new_tokens && pos + 1 < static_cast<int>(max_ctx_); ++step) {
        if (next_tok == GlimmerConfig::kEosTokenId || next_tok == GlimmerConfig::kEotTokenId) break;
        if (!forward_ar(next_tok, pos++, next_tok)) return false;
        gen_ids.push_back(next_tok);
      }
    }
    auto t_dec1 = std::chrono::steady_clock::now();
    const double dec_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    // The anchor came from prefill, including in --max-tokens 1 profiles.
    const uint32_t dec_steps = gen_ids.empty() ? 0U : static_cast<uint32_t>(gen_ids.size() - 1);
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
                dec_steps, dec_ms, dec_tok_s, dec_steps ? dec_ms / dec_steps : 0.0);
    if (df2_.loaded && df2_rounds > 0) {
      std::printf("  DFlash2: rounds=%u | avg_accept=%.2f tok/r | %.2f ms/r (draft=%.2f verify=%.2f ctx=%.2f)\n",
                  df2_rounds, static_cast<double>(dec_steps) / df2_rounds, dec_ms / df2_rounds,
                  df2_draft_ms / df2_rounds, df2_verify_ms / df2_rounds, df2_ctx_ms / df2_rounds);
    }
    if (use_history_) std::printf("  History: %lld bypassed drafts\n", static_cast<long long>(history_rounds));
    std::printf("  Token IDs:");
    for (size_t i = 0; i < std::min<size_t>(gen_ids.size(), trace_rounds_ ? gen_ids.size() : 24U); ++i) std::printf(" %d", gen_ids[i]);
    std::printf("\n");
    if (show_text && tokenizer_loaded_) {
      const auto body = user_reply_body(gen_ids, [&](auto header) {
        return tokenizer_.decode(header, true);
      });
      std::string decoded = tokenizer_.decode(body, false);
      std::printf("  Output : %s\n", decoded.c_str());
    }
    if (std::getenv("STRATA_GLIMMER_DIAG")) {
      if (df2_rounds > 0) {
        // DFlash uses batched d_bx_ and can reuse d_logits_ as Split-K scratch.
        std::printf("  [DIAG] Single-token state unavailable after DFlash-2. "
                    "Use STRATA_GLIMMER_DUMP_LOGITS_PATH for verify logits.\n");
        return true;
      }
      std::vector<float> h_logits(cfg_.vocab_size);
      (void)hipMemcpy(h_logits.data(), d_logits_, cfg_.vocab_size * sizeof(float), hipMemcpyDeviceToHost);
      std::vector<int32_t> idx(cfg_.vocab_size);
      for (uint32_t i = 0; i < cfg_.vocab_size; ++i) idx[i] = static_cast<int32_t>(i);
      const size_t top_n = std::min<size_t>(8U, idx.size());
      std::partial_sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(top_n), idx.end(),
                        [&](int32_t a, int32_t b) {
                          const float la = std::isfinite(h_logits[a]) ? h_logits[a] : -1e30f;
                          const float lb = std::isfinite(h_logits[b]) ? h_logits[b] : -1e30f;
                          return la > lb;
                        });
      std::printf("  [DIAG] Top-8 logits (last step): ");
      for (int k = 0; k < 8; ++k) {
        std::printf("(%d:%.3f) ", idx[k], h_logits[idx[k]]);
      }
      if (cfg_.vocab_size > 40171U) {
        std::printf("\n  [DIAG] Tokyo(40171)=%.3f\n", h_logits[40171]);
      } else {
        std::printf("\n");
      }
      std::vector<float> h_x(cfg_.hidden_size);
      (void)hipMemcpy(h_x.data(), d_x_, cfg_.hidden_size * sizeof(float), hipMemcpyDeviceToHost);
      double ss = 0.0; float mx = 0.0f; int nans = 0;
      for (float v : h_x) { if (!std::isfinite(v)) ++nans; else { ss += double(v)*v; mx = std::max(mx, std::abs(v)); } }
      std::printf("  [DIAG] final d_x rms=%.4f max=%.4f nans=%d\n", std::sqrt(ss / cfg_.hidden_size), mx, nans);
    }
    return true;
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

  std::string decode_token_chunk_utf8(
      const std::vector<int32_t>& chunk,
      tokenizer::Utf8StreamDecoder& dec) const {
    if (!tokenizer_loaded_ || chunk.empty()) return "";
    std::string out;
    for (int32_t id : chunk) {
      out += dec.feed(tokenizer_.decode_token_bytes(id, false));
    }
    return out;
  }

  bool set_lora_scale(size_t idx, float new_scale) {
    if (idx >= loras_.size() || !std::isfinite(new_scale)) return false;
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
    if (stream_) { (void)hipStreamSynchronize(stream_); }
    if (stream_ctx_) { (void)hipStreamSynchronize(stream_ctx_); ctx_inflight_ = false; }
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
      if (verify_graph_exec_m8_) { (void)hipGraphExecDestroy(verify_graph_exec_m8_); verify_graph_exec_m8_ = nullptr; }
      if (verify_graph_exec_m1_) { (void)hipGraphExecDestroy(verify_graph_exec_m1_); verify_graph_exec_m1_ = nullptr; }
    if (verify_pre_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_pre_tap_graph_exec_); verify_pre_tap_graph_exec_ = nullptr; }
    if (verify_post_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_post_tap_graph_exec_); verify_post_tap_graph_exec_ = nullptr; }
    if (verify_tree_graph_exec_) { (void)hipGraphExecDestroy(verify_tree_graph_exec_); verify_tree_graph_exec_ = nullptr; }
    ++lora_epoch_;
    prefix_cache_.invalidate(lora_epoch_);
    return true;
  }

  strata::glimmer::guard::Iq3I8WmmaPolicy iq3_i8_policy_summary() const noexcept {
    const char* sudot4_env = std::getenv("STRATA_GLIMMER_M16_SUDOT4");
    const bool sudot4 = (sudot4_env != nullptr && sudot4_env[0] != '\0' && sudot4_env[0] != '0');
    const bool bufs_ready = (d_bq8_i8_ != nullptr && d_bq8_scale_ != nullptr &&
                             d_bffn_q8_i8_ != nullptr && d_bffn_q8_scale_ != nullptr);
    return strata::glimmer::guard::resolve_iq3_i8_wmma_policy(
        iq3_i8_wmma_mode_,
        strata::glimmer::guard::Iq3I8WmmaRuntimeContext{
            repacked16_, sudot4, bufs_ready, true, 16},
        strata::glimmer::guard::kDefaultEnableIq3I8Wmma);
  }

  std::string status_json() const {
    size_t free_b = 0, total_b = 0;
    (void)hipMemGetInfo(&free_b, &total_b);
    std::ostringstream oss;
    oss << "{\"status\":\"ok\",\"model\":\"muse-glimmer-1.5-30b\",\"arch\":\"muse_glimmer_1_5\""
        << ",\"dflash2\":" << (df2_.loaded ? "true" : "false")
        << ",\"repacked16\":" << (repacked16_ ? "true" : "false")
        << ",\"kv_global_q8\":" << (use_q8_global_kv_ ? "true" : "false")
        << ",\"kv_global_q4\":" << (use_q4_global_kv_ ? "true" : "false")
        << ",\"max_ctx\":" << max_ctx_
        << ",\"glob_kv_cap\":" << glob_kv_cap_
        << ",\"vram_free_mib\":" << (free_b / (1024ULL * 1024ULL))
        << ",\"vram_total_mib\":" << (total_b / (1024ULL * 1024ULL))
        << ",\"overlap_ctx\":" << (use_overlap_ctx_ ? "true" : "false")
        << ",\"ze_tree\":" << (use_ze_tree_ ? "true" : "false")
        << ",\"iq3_nobank\":" << (use_iq3_nobank_ ? "true" : "false")
        << ",\"iq3_skew\":" << (use_iq3_skew_ ? "true" : "false")
        << ",\"iq3_direct_a\":" << (use_iq3_direct_a_ ? "true" : "false")
        << ",\"iq3_copy_mode\":\"" << iq3_copy_mode_ << "\""
        << ",\"lmhead_split\":" << (use_lmhead_split_ ? "true" : "false")
        << ",\"lmhead_bn\":" << lmhead_bn_
        << ",\"df2_lmhead_fused\":" << df2_lmhead_fused_
        << ",\"fused_lora16\":" << (use_fused_lora16_ ? "true" : "false")
        << ",\"lora_shared_x\":" << (use_lora_shared_x_ ? "true" : "false")
        << ",\"lora_packed\":" << (use_lora_packed_ ? "true" : "false")
        << ",\"df2_draft_fuse\":" << (use_df2_draft_fuse_ ? "true" : "false")
        << ",\"iq3_i8_wmma_mode\":\"" << strata::glimmer::guard::iq3_i8_wmma_mode_name(iq3_i8_wmma_mode_) << "\""
        << ",\"iq3_i8_wmma_default\":" << (strata::glimmer::guard::kDefaultEnableIq3I8Wmma ? "true" : "false")
        << ",\"iq3_i8_wmma_active\":" << ((use_iq3_i8_wmma_ && repacked16_) ? "true" : "false")
        << ",\"prefix_reused_tokens\":" << prefix_cache_.total_reused_tokens
        << ",\"prefix_hit_rate\":" << prefix_cache_.prefix_hit_rate()
        << ",\"prefix_token_reuse_rate\":" << prefix_cache_.token_reuse_rate()
        << ",\"prefix_hits\":" << prefix_cache_.prefix_hits
        << ",\"prefix_requests\":" << prefix_cache_.total_requests
        << ",\"prefix_cached_tokens\":" << prefix_cache_.cached_tokens.size()
        << ",\"prefix_cache_generation\":" << prefix_cache_.cache_generation
        << ",\"lora_epoch\":" << lora_epoch_
        << ",\"loras\":[";
    for (size_t i = 0; i < loras_.size(); ++i) {
      if (i > 0) oss << ",";
      const float sc = std::isfinite(loras_[i]->user_scale) ? loras_[i]->user_scale : 0.0f;
      oss << "{\"index\":" << i << ",\"path\":\"" << serve_sse::json_escape(loras_[i]->path)
          << "\",\"scale\":" << sc << "}";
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
      uint32_t& out_gen_count,
      serve_sse::StreamMetrics* out_metrics = nullptr,
      const std::function<bool()>& on_prefill_keepalive = {}) {
    out_gen_count = 0;
    if (prompt_ids.empty() || max_new_tokens == 0) return "stop";

    if (!prepare_generation_layout()) return "error";
    // Truncate if prompt exceeds max_ctx_ - 32
    const int max_p = std::max(1, static_cast<int>(max_ctx_) - 32);
    const int total_p = std::min(static_cast<int>(prompt_ids.size()), max_p);
    const std::vector<int32_t> active_prompt(
        prompt_ids.begin(), prompt_ids.begin() + total_p);

    prefix_cache_.has_q8_global_kv = (use_q8_global_kv_ || use_q4_global_kv_);
    const auto reuse = prefix_cache_.plan_reuse(active_prompt, lora_epoch_);
    const int start_off = static_cast<int>(reuse.reuse_len);

    const auto t_prefill_start = std::chrono::steady_clock::now();
    int32_t next_tok = 0;
    const bool prefill_ok = run_prefill_chunks(active_prompt, start_off, next_tok, on_prefill_keepalive, true);
    (void)hipStreamSynchronize(stream_);
    if (!prefill_ok) {
      prefix_cache_.invalidate(lora_epoch_);
      return "error";
    }
    const auto t_decode_start = std::chrono::steady_clock::now();
    const double prefill_ms =
        std::chrono::duration<double, std::milli>(t_decode_start - t_prefill_start).count();
    uint64_t df2_steps = 0;
    uint64_t df2_accepted = 0;

    std::vector<int32_t> kv_gen_tokens;
    kv_gen_tokens.reserve(static_cast<size_t>(max_new_tokens) + 16U);

    auto finish_turn = [&](const char* reason) -> std::string {
      if (ctx_inflight_) {
        (void)hipStreamSynchronize(stream_ctx_);
        ctx_inflight_ = false;
      }
      if (reason != nullptr && std::strcmp(reason, "error") == 0) {
        prefix_cache_.invalidate(lora_epoch_);
      } else {
        prefix_cache_.record_turn_completion(active_prompt, kv_gen_tokens, reuse, lora_epoch_);
      }
      if (out_metrics != nullptr) {
        out_metrics->prompt_tokens = active_prompt.size();
        out_metrics->completion_tokens = out_gen_count;
        out_metrics->cached_tokens = reuse.reuse_len;
        out_metrics->prefill_ms = prefill_ms;
        out_metrics->decode_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_decode_start).count();
        out_metrics->df2_avg_accept = (df2_steps > 0)
            ? (static_cast<double>(df2_accepted) / static_cast<double>(df2_steps))
            : 0.0;
      }
      return reason;
    };

    auto is_stop = [](int32_t t) {
      return t == GlimmerConfig::kEosTokenId || t == GlimmerConfig::kEotTokenId;
    };
    if (is_stop(next_tok)) return finish_turn("stop");

    ++out_gen_count;
    if (!on_tokens({next_tok})) return finish_turn("stop");

    int pos = total_p;
    if (df2_.loaded && !df2_.slab_offloaded && df2_.d_slab != nullptr) {
      adaptive_width_ctrl_.reset();
      HistoryProposal history(use_history_, active_prompt, next_tok);
      w5_step_gate_ = w5::DualEventStepGate{};
      std::vector<int32_t> block16;
      std::vector<int32_t> verify_argmax;
      std::vector<int32_t> chunk;
      chunk.reserve(static_cast<size_t>(df2_.block_size));
      while (out_gen_count < max_new_tokens && pos + df2_.block_size < static_cast<int>(max_ctx_)) {
        const int active_m = adaptive_width_ctrl_.current_width(df2_.block_size);
        if (!history.propose(active_m, block16)) df2_draft_block(next_tok, pos, block16, active_m);
        df2_tree::TreeSpec16 tree{};
        const bool tree_active = try_build_ze_tree(next_tok, block16, tree);
        if (tree_active) {
          df2_tree::TreeVerifyResult vr{};
          (void)verify_and_commit_ze_tree(tree, pos, verify_argmax, vr, /*sync_after_commit=*/true);
          const int L = static_cast<int>(vr.accepted_len);
          if (L <= 0) return finish_turn("error");
          ++df2_steps;
          df2_accepted += static_cast<uint64_t>(L);
          for (int k = 0; k < L; ++k) {
            kv_gen_tokens.push_back(
                tree.tokens[vr.accepted_node_indices[static_cast<size_t>(k)]]);
          }

          chunk.clear();
          bool hit_stop = false;
          for (int k = 0; k < L && out_gen_count < max_new_tokens; ++k) {
            const int32_t tok = vr.accepted_tokens[static_cast<size_t>(k)];
            if (is_stop(tok)) {
              hit_stop = true;
              break;
            }
            chunk.push_back(tok);
            next_tok = tok;
            ++out_gen_count;
          }
          pos += L;
          if (!chunk.empty() && !on_tokens(chunk)) return finish_turn("stop");
          if (hit_stop) return finish_turn("stop");
        } else {
          if (block16.size() != static_cast<size_t>(active_m) ||
              !forward_batched(block16.data(), active_m, pos, /*capture_taps=*/true,
                               /*logits_all=*/true, verify_argmax, /*use_tree=*/false) ||
              verify_argmax.size() < static_cast<size_t>(active_m)) {
            return finish_turn("error");
          }
          const int L = commit_linear_round(history, block16, verify_argmax, pos);
          ++df2_steps;
          df2_accepted += static_cast<uint64_t>(L);
          for (int k = 0; k < L; ++k) {
            kv_gen_tokens.push_back(block16[static_cast<size_t>(k)]);
          }

          chunk.clear();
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
          if (!chunk.empty() && !on_tokens(chunk)) return finish_turn("stop");
          if (hit_stop) return finish_turn("stop");
        }
      }
    } else {
      std::vector<int32_t> single_tok(1, 0);
      while (out_gen_count < max_new_tokens && pos + 1 < static_cast<int>(max_ctx_)) {
        const int32_t fed_tok = next_tok;
        if (!forward_ar(fed_tok, pos++, next_tok)) {
          prefix_cache_.invalidate(lora_epoch_);
          return "error";
        }
        kv_gen_tokens.push_back(fed_tok);
        if (is_stop(next_tok)) return finish_turn("stop");
        ++out_gen_count;
        single_tok[0] = next_tok;
        if (!on_tokens(single_tok)) return finish_turn("stop");
      }
    }
    return finish_turn("length");
  }

  void release() {
    if (stream_) { (void)hipStreamSynchronize(stream_); }
    if (stream_ctx_) { (void)hipStreamSynchronize(stream_ctx_); }
    ctx_inflight_ = false;
    if (decode_graph_exec_) { (void)hipGraphExecDestroy(decode_graph_exec_); decode_graph_exec_ = nullptr; }
    if (verify_graph_exec_) { (void)hipGraphExecDestroy(verify_graph_exec_); verify_graph_exec_ = nullptr; }
      if (verify_graph_exec_m8_) { (void)hipGraphExecDestroy(verify_graph_exec_m8_); verify_graph_exec_m8_ = nullptr; }
      if (verify_graph_exec_m1_) { (void)hipGraphExecDestroy(verify_graph_exec_m1_); verify_graph_exec_m1_ = nullptr; }
    if (verify_pre_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_pre_tap_graph_exec_); verify_pre_tap_graph_exec_ = nullptr; }
    if (verify_post_tap_graph_exec_) { (void)hipGraphExecDestroy(verify_post_tap_graph_exec_); verify_post_tap_graph_exec_ = nullptr; }
    if (verify_tree_graph_exec_) { (void)hipGraphExecDestroy(verify_tree_graph_exec_); verify_tree_graph_exec_ = nullptr; }
    if (draft_graph_exec_) { (void)hipGraphExecDestroy(draft_graph_exec_); draft_graph_exec_ = nullptr; }
      if (draft_graph_exec_m8_) { (void)hipGraphExecDestroy(draft_graph_exec_m8_); draft_graph_exec_m8_ = nullptr; }
    df2_.release();
    free_batched_scratch();
    loras_.clear();
    prefix_cache_.invalidate(lora_epoch_);
    if (ev_draft_retire_) { (void)hipEventDestroy(ev_draft_retire_); ev_draft_retire_ = nullptr; }
    if (ev_ctx_done_) { (void)hipEventDestroy(ev_ctx_done_); ev_ctx_done_ = nullptr; }
    if (ev_tap_ready_) { (void)hipEventDestroy(ev_tap_ready_); ev_tap_ready_ = nullptr; }
    if (stream_ctx_) { (void)hipStreamDestroy(stream_ctx_); stream_ctx_ = nullptr; }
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
    auto free_host_pinned = [](auto*& hp) {
      if (hp) { (void)strata_glimmer_hip_free_host(hp); hp = nullptr; }
    };
    free_host_pinned(h_block16_pinned_);
    free_host_pinned(h_verify_argmax_pinned_);
    free_host_pinned(h_step_state_pinned_);
    free_ptr(d_argmax_id_);
    free_ptr(d_lmhead_part_val_);
    free_ptr(d_lmhead_part_idx_);
    free_ptr(d_argmax_val_);
    free_ptr(d_q8_splitk_ws_);
    free_ptr(d_verify_splitk_tickets_);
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
  hipStream_t stream_ctx_ = nullptr;
  hipEvent_t ev_tap_ready_ = nullptr;
  hipEvent_t ev_ctx_done_ = nullptr;
  hipEvent_t ev_draft_retire_ = nullptr;
  bool ctx_inflight_ = false;
  w5::CaptureBucketList w5_capture_buckets_ = w5::compute_capture_buckets(16u, true);
  w5::DualEventStepGate w5_step_gate_{};
  void* d_weights_slab_ = nullptr;
  size_t weights_slab_bytes_ = 0;
  void* d_swa_kv_slab_ = nullptr;
  size_t swa_kv_slab_bytes_ = 0;
  void* d_kv_slab_ = nullptr;
  size_t kv_slab_bytes_ = 0;
  uint32_t glob_kv_cap_ = 0;

  const uint8_t* d_tok_embd_ = nullptr;
  const uint8_t* h_tok_embd_ = nullptr;  // Wave s11p58: CPU-resident token_embd pointer
  bool embd_cpu_resident_ = false;
  uint32_t qtype_tok_embd_ = 12U;
  uint32_t qtype_lm_head_ = 12U;
  bool is_uniform_iq3xxs_q4k_ = true;
  bool any_unfused_kv_ = false;
  bool use_lmhead_w3_quant_ = false;
  strata::glimmer::embd::HostEmbdTable h_tok_embd_tbl_{};
  std::vector<float> h_emb_row_f32_;
  std::vector<float> h_bx_embd_;
  float* d_lmhead_part_val_ = nullptr;
  int32_t* d_lmhead_part_idx_ = nullptr;

  // Wave s11p63: Multi-format GPU token_embd dispatch (Q4_K=12, Q6_K=14, Q8_0=8, BF16=30).
  void dispatch_embd_gpu(int32_t token_id, float* d_dst, int H) const {
    switch (qtype_tok_embd_) {
      case 30U:
        e2e_hip::launch_embd_bf16(
            reinterpret_cast<const uint16_t*>(d_tok_embd_), token_id, d_dst, H, stream_);
        return;
      case 21U:
        df2_hip::launch_embd_iq3s_single(d_tok_embd_, token_id, d_dst, H, stream_);
        return;
      case 14U:
        e2e_hip::launch_embd_q6k(d_tok_embd_, token_id, d_dst, H, stream_);
        return;
      case 8U:
        e2e_hip::launch_embd_q8_0(d_tok_embd_, token_id, d_dst, H, stream_);
        return;
      case 12U:
      default:
        e2e_hip::launch_embd_q4k(d_tok_embd_, token_id, d_dst, H, stream_);
        return;
    }
  }

  void dispatch_embd_gpu_indirect(
      const e2e_hip::StepStateDev* d_state, float* d_dst, int H) const {
    switch (qtype_tok_embd_) {
      case 30U:
        e2e_hip::launch_embd_bf16_indirect(
            reinterpret_cast<const uint16_t*>(d_tok_embd_), d_state, d_dst, H, stream_);
        return;
      case 21U:
        df2_hip::launch_embd_iq3s_batched(
            d_tok_embd_, &d_state->token_id, d_dst, 1, H, 0, 1.0e-5f, stream_);
        return;
      case 14U:
        e2e_hip::launch_embd_q6k_indirect(d_tok_embd_, d_state, d_dst, H, stream_);
        return;
      case 8U:
        e2e_hip::launch_embd_q8_0_indirect(d_tok_embd_, d_state, d_dst, H, stream_);
        return;
      case 12U:
      default:
        e2e_hip::launch_embd_q4k_indirect(d_tok_embd_, d_state, d_dst, H, stream_);
        return;
    }
  }

  void dispatch_embd_gpu_batched(
      const int32_t* d_toks, float* d_dst, int M, int H,
      int apply_embd_norm, float eps, hipStream_t s) const {
    switch (qtype_tok_embd_) {
      case 30U:
        df2_hip::launch_embd_bf16_batched(
            reinterpret_cast<const uint16_t*>(d_tok_embd_), d_toks, d_dst, M, H,
            apply_embd_norm, eps, s);
        return;
      case 21U:
        df2_hip::launch_embd_iq3s_batched(
            d_tok_embd_, d_toks, d_dst, M, H, apply_embd_norm, eps, s);
        return;
      case 14U:
        df2_hip::launch_embd_q6k_batched(
            d_tok_embd_, d_toks, d_dst, M, H, apply_embd_norm, eps, s);
        return;
      case 8U:
        df2_hip::launch_embd_q8_0_batched(
            d_tok_embd_, d_toks, d_dst, M, H, apply_embd_norm, eps, s);
        return;
      case 12U:
      default:
        df2_hip::launch_embd_q4k_batched(
            d_tok_embd_, d_toks, d_dst, M, H, apply_embd_norm, eps, s);
        return;
    }
  }

  void upload_cpu_embd_row(int32_t tok, float* d_dst) {
    if (h_emb_row_f32_.size() < cfg_.hidden_size) {
      h_emb_row_f32_.assign(cfg_.hidden_size, 0.0f);
    }
    const auto st = strata::glimmer::embd::lookup_embd_row(
        h_tok_embd_tbl_, tok, std::span<float>(h_emb_row_f32_.data(), cfg_.hidden_size));
    if (st != strata::glimmer::embd::LookupStatus::kOk) {
      std::fill(h_emb_row_f32_.begin(), h_emb_row_f32_.end(), 0.0f);
    }
    (void)hipMemcpyAsync(d_dst, h_emb_row_f32_.data(),
                         static_cast<size_t>(cfg_.hidden_size) * sizeof(float),
                         hipMemcpyHostToDevice, stream_);
  }

  void dispatch_gemv_mixed_f32(const uint8_t* d_w, uint32_t qtype,
                               const float* d_x_f32, float* d_y, int N, int K) {
    if (qtype == 18U) {
      e2e_hip::launch_gemv_iq3xxs(d_w, d_x_f32, d_y, N, K, stream_);
      return;
    }
    if (qtype == 8U) {
      e2e_hip::launch_gemv_q8_0(d_w, d_x_f32, d_y, N, K, stream_);
      return;
    }
    if (qtype == 12U) {
      e2e_hip::launch_lmhead_q4k_softcap(d_w, d_x_f32, d_y, N, K, 1.0f, 0.0f, stream_);
      return;
    }
    (void)df2_hip::launch_gsq_rco_gemv_wave32(
        static_cast<int32_t>(qtype), d_w, d_x_f32, d_y, N, K, stream_);
  }

  void dispatch_proj_batched_by_qtype(const uint8_t* d_w, uint32_t qtype,
                                      const uint16_t* d_x_f16, const float* d_x_f32,
                                      float* d_y_f32, int M, int N, int K) {
    if (qtype == 18U) {
      df2_hip::launch_gemm_wmma_iq3xxs(d_w, d_x_f16, d_y_f32, M, N, K, stream_, repacked16_);
      return;
    }
    if (qtype == 8U) {
      df2_hip::launch_gemm_wmma_q8_0(d_w, d_x_f16, d_y_f32, M, N, K, stream_);
      return;
    }
    if (qtype == 12U) {
      df2_hip::launch_gemm_wmma_q4k(d_w, d_x_f16, d_y_f32, M, N, K, 1.0f, 0.0f, stream_, repacked16_);
      return;
    }
    if (qtype == 21U && repacked16_) {
      df2_hip::launch_gemm_wmma_iq3s_tile16_f16(d_w, d_x_f16, d_y_f32, M, N, K, stream_);
      return;
    }
    if (qtype == 13U && repacked16_) {
      df2_hip::launch_gemm_wmma_q5k_tile16_f16(d_w, d_x_f16, d_y_f32, M, N, K, stream_);
      return;
    }
    if (qtype == 14U && repacked16_) {
      df2_hip::launch_gemm_wmma_q6k_tile16_f16(d_w, d_x_f16, d_y_f32, M, N, K, stream_);
      return;
    }
    if (!use_gsq_no_wmma_ &&
        df2_hip::launch_gsq_rco_gemm_f16_wave32(
            static_cast<int32_t>(qtype), d_w, d_x_f16, d_y_f32, M, N, K, stream_)) {
      return;
    }
    (void)df2_hip::launch_gsq_rco_gemm_wave32(
        static_cast<int32_t>(qtype), d_w, d_x_f32, d_y_f32, M, N, K, stream_);
  }

  [[nodiscard]] bool try_lmhead_wmma_iq4xs(const uint16_t* d_x_f16, int M, int V, int H) {
    if ((qtype_lm_head_ != 23U && qtype_lm_head_ != 14U && qtype_lm_head_ != 13U) ||
        d_x_f16 == nullptr || d_blogits_ == nullptr ||
        M <= 0 || M > 16) {
      return false;
    }
    if (qtype_lm_head_ == 14U && repacked16_) {
      df2_hip::launch_lmhead_wmma_q6k_argmax(
          d_lm_head_, d_x_f16, d_blogits_,
          d_blm_part_v_, d_blm_part_i_, d_bargmax_,
          M, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
      return true;
    }
    if (qtype_lm_head_ == 13U && repacked16_) {
      df2_hip::launch_gemm_wmma_q5k_tile16_f16(d_lm_head_, d_x_f16, d_blogits_, M, V, H, stream_);
      df2_hip::launch_argmax_batched_f32(d_blogits_, M, V, d_bargmax_, stream_);
      return true;
    }
    if (!df2_hip::launch_gsq_rco_gemm_f16_wave32(
            static_cast<int32_t>(qtype_lm_head_), d_lm_head_, d_x_f16, d_blogits_, M, V, H, stream_)) {
      return false;
    }
    df2_hip::launch_argmax_batched_f32(d_blogits_, M, V, d_bargmax_, stream_);
    return true;
  }

  [[nodiscard]] bool try_lmhead_quant_argmax_single(const float* d_x_f32, int V, int H) {
    if (!use_lmhead_w3_quant_ || d_lmhead_part_val_ == nullptr || d_lmhead_part_idx_ == nullptr) {
      return false;
    }
    return df2_hip::launch_lmhead_quant_fused_softcap_argmax_w3(
        qtype_lm_head_, d_lm_head_, d_x_f32,
        d_lmhead_part_val_, d_lmhead_part_idx_, d_argmax_id_,
        1, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
  }

  [[nodiscard]] bool try_lmhead_quant_argmax_batched(const float* d_x_f32, int M, int V, int H) {
    if (!use_lmhead_w3_quant_ || M > 16) return false;
    return df2_hip::launch_lmhead_quant_fused_softcap_argmax_w3(
        qtype_lm_head_, d_lm_head_, d_x_f32,
        d_blm_part_v_, d_blm_part_i_, d_bargmax_,
        M, V, H, cfg_.output_multiplier, cfg_.final_logit_softcap, stream_);
  }
  const float* d_output_norm_ = nullptr;
  const uint8_t* d_lm_head_ = nullptr;
  std::vector<LayerDevicePtrs> layers_;
  std::vector<uint16_t*> d_k_caches_;
  std::vector<uint16_t*> d_v_caches_;
  std::vector<uint8_t*> d_k_caches_q8_;
  std::vector<uint8_t*> d_v_caches_q8_;
  guard::TargetSwaLayout swa_layout_{};
  bool use_q8_global_kv_ = false;
  bool use_q4_global_kv_ = false;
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
  e2e_hip::StepStateDev* h_step_state_pinned_ = nullptr;  // 8 B pinned (nullable fallback)
  int32_t* h_block16_pinned_ = nullptr;                   // 64 B pinned (16 * int32_t)
  int32_t* h_verify_argmax_pinned_ = nullptr;             // 64 B pinned (16 * int32_t)
  int32_t* d_argmax_id_ = nullptr;
  float* d_argmax_val_ = nullptr;
  float* d_q8_splitk_ws_ = nullptr;  // 16,640 floats = 66,560 B (Lean Thm 92)
  uint32_t* d_verify_splitk_tickets_ = nullptr;  // 512 uint32_t = 2,048 B (disjoint from d_q8_splitk_ws_)
  hipGraphExec_t decode_graph_exec_ = nullptr;
  hipGraphExec_t verify_graph_exec_ = nullptr;
  hipGraphExec_t verify_graph_exec_m8_ = nullptr;
  hipGraphExec_t verify_graph_exec_m1_ = nullptr;
  hipGraphExec_t verify_pre_tap_graph_exec_ = nullptr;
  hipGraphExec_t verify_post_tap_graph_exec_ = nullptr;
  hipGraphExec_t draft_graph_exec_ = nullptr;
  hipGraphExec_t draft_graph_exec_m8_ = nullptr;
  strata::glimmer::adaptive_width::AdaptiveDraftWidthController adaptive_width_ctrl_{
      strata::glimmer::adaptive_width::make_default_config(
          strata::glimmer::adaptive_width::env_enabled())};
  bool use_q8_1_ = true;
  bool use_fdot2_ = false;
  bool use_hip_graph_ = true;
  bool use_df2_draft_graph_ = true;
  bool use_overlap_ctx_ = true;
  bool use_kv_splitk4_ = true;
  bool use_gsq_no_wmma_ = false;
  uint64_t lora_epoch_ = 0U;
  serve_prefix::PrefixKvCacheState prefix_cache_{};
  bool repacked16_ = false;
  bool repack_failed_ = false;
  std::vector<int32_t> ar_argmax_{0};

  DFlash2GpuModel df2_{};
  const uint8_t* df2_offloaded_old_base_ = nullptr;
  int batched_cap_ = 0;
  int32_t* d_btoks_ = nullptr;
  float* d_bx_ = nullptr;
  float* d_bnorm_ = nullptr;
  uint16_t* d_bnorm_f16_ = nullptr;
  float* d_bq_ = nullptr;
  float* d_bk_ = nullptr;
  float* d_bk_part_ = nullptr;
  float* d_bv_part_ = nullptr;
  float* d_bv_ = nullptr;
  float* d_bgate_ = nullptr;
  float* d_battn_f32_ = nullptr;
  uint16_t* d_battn_f16_ = nullptr;
  float* d_bproj_ = nullptr;
  float* d_battn_pool_ = nullptr;
  bool battn_f16_aliased_ = false;
  vision_pipeline::GlimmerVisionPipeline* vision_pipeline_ = nullptr;
  vision_pipeline::IVisionEncoderBackend* vision_gpu_backend_ = nullptr;
  float* d_bffn_gate_ = nullptr;
  float* d_bffn_up_ = nullptr;
  uint16_t* d_bffn_f16_ = nullptr;
  float* d_blogits_ = nullptr;
  int32_t* d_bargmax_ = nullptr;
  float* d_blm_part_v_ = nullptr;
  int32_t* d_blm_part_i_ = nullptr;
  float* d_blora_tmp_ = nullptr;
  size_t blora_tmp_cap_floats_ = 0;
  uint16_t* d_btaps_f16_ = nullptr;
  uint8_t* d_bxq8_ = nullptr;

  // --- Zero-Entropy 16-Node Tree Verify & KV Compaction (STRATA_GLIMMER_ZE_TREE) ---
  bool use_ze_tree_ = false;
  bool use_iq3_nobank_ = true;
  bool use_iq3_skew_ = true;
  bool use_iq3_direct_a_ = false;
  const char* iq3_copy_mode_ = "default";
  bool use_lmhead_split_ = true;
  int lmhead_bn_ = 64;
  int df2_lmhead_fused_ = 0;
  bool use_fused_lora16_ = true;
  bool use_lora_shared_x_ = false;
  bool use_lora_packed_ = false;
  bool use_history_ = false;
  bool trace_rounds_ = false;
  bool use_mixed_iq3_gu_ = false;
  bool use_df2_draft_fuse_ = false;
  strata::glimmer::guard::Iq3I8WmmaMode iq3_i8_wmma_mode_ =
      strata::glimmer::guard::Iq3I8WmmaMode::kOff;
  bool use_iq3_i8_wmma_ = false;
  int8_t* d_bq8_i8_ = nullptr;
  float* d_bq8_scale_ = nullptr;
  int8_t* d_bffn_q8_i8_ = nullptr;
  float* d_bffn_q8_scale_ = nullptr;
  std::string dump_logits_path_;
  int dump_logits_max_rounds_ = 0;
  int dump_logits_rounds_done_ = 0;
  int32_t dump_logits_rows_written_ = 0;
  float ze_tree_margin_ = 2.0f;
  uint32_t ze_tree_max_branches_ = 4;
  int32_t* d_tree_depth_ = nullptr;
  uint16_t* d_tree_masks_ = nullptr;
  int32_t* d_accepted_nodes_ = nullptr;
  void* d_tree_kv_slab_ = nullptr;
  size_t tree_kv_slab_bytes_ = 0;
  std::vector<uint16_t*> d_k_tree_f16_;
  std::vector<uint16_t*> d_v_tree_f16_;
  std::vector<uint8_t*> d_k_tree_q8_;
  std::vector<uint8_t*> d_v_tree_q8_;
  uint16_t* d_btaps_compact_f16_ = nullptr;
  hipGraphExec_t verify_tree_graph_exec_ = nullptr;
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
  {
    const auto w8_11 = strata::glimmer::w7_hotpath::probe_w8_w11_arm_status();
    const int32_t active_arms = strata::glimmer::w7_hotpath::count_active_w8_w11_arms(w8_11);
    const uint64_t reserve_mib = strata::glimmer::w7_hotpath::compute_vram_reserve_mib_w10_via_w7(
        strata::glimmer::w10_vram_pinload::kRx7800XtTypicalLiveFreeMiB);
    std::cout << "[W7-W11] master=" << (w8_11.master_enabled ? 1 : 0)
              << " active_arms=" << active_arms << "/" << strata::glimmer::w7_hotpath::kW8ToW11HeaderCount
              << " w10_reserve_mib=" << reserve_mib << "\n";
    const auto i8_pol = runner.iq3_i8_policy_summary();
    std::cout << "[IQ3_I8_WMMA] mode=" << strata::glimmer::guard::iq3_i8_wmma_mode_name(i8_pol.mode)
              << " default=" << (i8_pol.default_enabled ? "on" : "off")
              << " active=" << (i8_pol.active ? 1 : 0)
              << " reason=" << i8_pol.reason << "\n";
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
    if (!runner.generate_and_bench(req.prompt_text, req.max_tokens, rep == 0U, req.direct_answer)) return 1;
  }
  return 0;
#else
  (void)req;
  std::cerr << "Error: strata-glimmer was built without STRATA_ENABLE_HIP\n";
  return 1;
#endif
}

namespace {

// Wave s11p67: dead serve_json_escape removed; socket send loop delegated to glimmer_serve_sse_utils.hpp.
inline bool serve_send_all(int fd, std::string_view data) noexcept {
  return strata::glimmer::serve_sse::send_all(fd, data);
}

[[maybe_unused]] void serve_send_json(int fd, int status, std::string_view status_text, std::string_view body) {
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


struct ParsedChatReq {
  std::vector<std::pair<std::string, std::string>> messages;
  uint32_t max_tokens = 1024U;
  bool stream = false;
  std::string model = "muse-glimmer-1.5-30b";
  serve_sse::StopSequenceConfig stop{};
  bool include_usage = false;
};

[[maybe_unused]] bool parse_openai_chat_request(const std::string& body, ParsedChatReq& out) {
  if (!serve_sse::parse_openai_stop_sequences(body, out.stop)) return false;
  out.include_usage = serve_sse::parse_openai_include_usage(body);
  // Parse "stream": true/false
  auto find_key = [&](const std::string& key) -> size_t {
    return serve_sse::find_top_level_key(body, key);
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
    if (serve_sse::parse_json_string(body, p, m) && !m.empty()) out.model = m;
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
        if (rp != std::string::npos) (void)serve_sse::parse_json_string(obj, rp, role);
      }
    }
    size_t cp = obj.find("\"content\"");
    if (cp != std::string::npos) {
      cp = obj.find(':', cp + 9);
      if (cp != std::string::npos) {
        ++cp;
        while (cp < obj.size() && (obj[cp] == ' ' || obj[cp] == '\t' || obj[cp] == '\r' || obj[cp] == '\n')) ++cp;
        if (cp < obj.size() && obj[cp] == '"') {
          (void)serve_sse::parse_json_string(obj, cp, content);
        } else if (cp < obj.size() && obj[cp] == '[') {
          // Multi-part OpenAI content array: concatenate all "text": "..." parts
          size_t tp = cp;
          while ((tp = obj.find("\"text\"", tp)) != std::string::npos) {
            tp = obj.find(':', tp + 6);
            if (tp == std::string::npos) break;
            tp = obj.find('"', tp + 1);
            if (tp == std::string::npos) break;
            std::string part;
            if (serve_sse::parse_json_string(obj, tp, part)) {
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
    timeval rcv_tv{};
    rcv_tv.tv_sec = 5;
    rcv_tv.tv_usec = 0;
    (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
    timeval snd_tv{};
    snd_tv.tv_sec = 30;
    snd_tv.tv_usec = 0;
    (void)::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));

    // Read full HTTP request (strict line-by-line header parser, 16 KiB header cap, 10s deadline)
    constexpr size_t kMaxHttpHeaderBytes = 16U * 1024U;
    constexpr size_t kMaxHttpBodyBytes = 4U * 1024U * 1024U;
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;
    bool hdr_too_large = false;
    bool hdr_bad_req = false;
    bool hdr_unsupported_te = false;
    bool req_timed_out = false;
    const auto req_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (raw.size() < kMaxHttpHeaderBytes + 4U + kMaxHttpBodyBytes) {
      if (std::chrono::steady_clock::now() >= req_deadline) {
        req_timed_out = true;
        break;
      }
      ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      raw.append(buf, static_cast<size_t>(n));
      if (header_end == std::string::npos) {
        header_end = raw.find("\r\n\r\n");
        if (header_end == std::string::npos) {
          if (raw.size() > kMaxHttpHeaderBytes) {
            hdr_too_large = true;
            break;
          }
          continue;
        }
        if (header_end > kMaxHttpHeaderBytes) {
          hdr_too_large = true;
          break;
        }
        bool seen_cl = false;
        size_t pos = raw.find("\r\n");
        while (pos != std::string::npos && pos < header_end) {
          pos += 2U;
          if (pos >= header_end) break;
          size_t next = raw.find("\r\n", pos);
          if (next == std::string::npos || next > header_end) next = header_end;
          const size_t colon = raw.find(':', pos);
          if (colon == std::string::npos || colon >= next) {
            hdr_bad_req = true;
            break;
          }
          std::string hname = raw.substr(pos, colon - pos);
          for (char& c : hname) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
          size_t vbeg = colon + 1U;
          while (vbeg < next && (raw[vbeg] == ' ' || raw[vbeg] == '\t')) ++vbeg;
          size_t vend = next;
          while (vend > vbeg && (raw[vend - 1U] == ' ' || raw[vend - 1U] == '\t')) --vend;
          if (hname == "transfer-encoding") {
            hdr_unsupported_te = true;
            break;
          }
          if (hname == "content-length") {
            if (seen_cl || vbeg == vend) {
              hdr_bad_req = true;
              break;
            }
            size_t parsed_cl = 0;
            for (size_t i = vbeg; i < vend; ++i) {
              const unsigned char ch = static_cast<unsigned char>(raw[i]);
              if (ch < '0' || ch > '9') {
                hdr_bad_req = true;
                break;
              }
              const size_t digit = static_cast<size_t>(ch - '0');
              if (parsed_cl > (std::numeric_limits<size_t>::max() - digit) / 10U) {
                parsed_cl = kMaxHttpBodyBytes + 1U;
                break;
              }
              parsed_cl = parsed_cl * 10U + digit;
            }
            if (hdr_bad_req) break;
            content_len = parsed_cl;
            seen_cl = true;
          }
          pos = next;
        }
        if (hdr_bad_req || hdr_unsupported_te || content_len > kMaxHttpBodyBytes) break;
      }
      if (header_end != std::string::npos && raw.size() >= header_end + 4U + content_len) break;
    }

    if (req_timed_out) {
      serve_send_json(cfd, 408, "Request Timeout", "{\"error\":{\"message\":\"Request read timed out\"}}");
      ::close(cfd);
      continue;
    }
    if (hdr_too_large) {
      serve_send_json(cfd, 431, "Request Header Fields Too Large", "{\"error\":{\"message\":\"Request headers too large\"}}");
      ::close(cfd);
      continue;
    }
    if (hdr_unsupported_te) {
      serve_send_json(cfd, 501, "Not Implemented", "{\"error\":{\"message\":\"Transfer-Encoding not supported\"}}");
      ::close(cfd);
      continue;
    }
    if (hdr_bad_req) {
      serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Malformed HTTP headers\"}}");
      ::close(cfd);
      continue;
    }
    if (header_end == std::string::npos) {
      ::close(cfd);
      continue;
    }
    if (content_len > kMaxHttpBodyBytes) {
      serve_send_json(cfd, 413, "Payload Too Large", "{\"error\":{\"message\":\"Request body too large\"}}");
      ::close(cfd);
      continue;
    }
    if (raw.size() < header_end + 4U + content_len) {
      serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Truncated request body\"}}");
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
      const size_t ip = serve_sse::find_top_level_key(body, "index");
      const size_t sp = serve_sse::find_top_level_key(body, "scale");
      if (ip != std::string::npos && sp != std::string::npos) {
        const char* istr = body.c_str() + ip;
        while (*istr == ' ' || *istr == '\t' || *istr == '\r' || *istr == '\n') ++istr;
        char* iend = nullptr;
        char* send = nullptr;
        errno = 0;
        const bool neg_idx = (*istr == '-');
        const unsigned long long idx_raw = neg_idx ? 0ULL : std::strtoull(istr, &iend, 10);
        const bool idx_erange = (errno == ERANGE);
        const float scale = std::strtof(body.c_str() + sp, &send);
        if (neg_idx || idx_erange || iend == istr || send == body.c_str() + sp || !std::isfinite(scale)) {
          serve_send_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid index or scale\"}}");
        } else if (runner.set_lora_scale(static_cast<size_t>(idx_raw), scale)) {
          serve_send_json(cfd, 200, "OK", runner.status_json());
        } else {
          serve_send_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"LoRA index out of range\"}}");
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

        serve_sse::StreamMetrics metrics;
        metrics.prompt_tokens = prompt_ids.size();
        serve_sse::StreamingStopMatcher stop_matcher(chat_req.stop);

        if (chat_req.stream) {
          const std::string sse_hdr =
              "HTTP/1.1 200 OK\r\n"
              "Content-Type: text/event-stream; charset=utf-8\r\n"
              "Cache-Control: no-cache\r\n"
              "Access-Control-Allow-Origin: *\r\n"
              "Connection: close\r\n\r\n";
          bool client_ok = serve_send_all(cfd, sse_hdr);

          tokenizer::Utf8StreamDecoder utf8_dec;
          std::string finish = client_ok
              ? runner.generate_stream(
                    prompt_ids, chat_req.max_tokens,
                    [&](const std::vector<int32_t>& chunk) -> bool {
                      const std::string fresh = runner.decode_token_chunk_utf8(chunk, utf8_dec);
                      if (fresh.empty()) return true;
                      auto sr = stop_matcher.push(fresh);
                      if (!sr.emit.empty()) {
                        client_ok = serve_send_all(
                            cfd, serve_sse::format_sse_delta_chunk(cid, chat_req.model, sr.emit));
                        if (!client_ok) return false;
                      }
                      if (sr.stopped) return false;
                      return true;
                    },
                    gen_count, &metrics,
                    [&]() -> bool {
                      client_ok = serve_send_all(cfd, ": keepalive\n\n");
                      return client_ok;
                    })
              : "error";

          if (client_ok && !stop_matcher.stopped()) {
            const std::string utf8_tail = utf8_dec.flush();
            if (!utf8_tail.empty()) {
              auto sr = stop_matcher.push(utf8_tail);
              if (!sr.emit.empty()) {
                client_ok = serve_send_all(
                    cfd, serve_sse::format_sse_delta_chunk(cid, chat_req.model, sr.emit));
              }
            }
          }
          if (stop_matcher.stopped()) {
            finish = "stop";
          } else if (client_ok) {
            const std::string tail = stop_matcher.flush();
            if (!tail.empty()) {
              client_ok = serve_send_all(
                  cfd, serve_sse::format_sse_delta_chunk(cid, chat_req.model, tail));
            }
          }
          if (client_ok) {
            (void)serve_send_all(
                cfd, serve_sse::format_sse_final_chunk(
                         cid, chat_req.model, finish, metrics,
                         chat_req.include_usage, /*append_done=*/true));
          }
        } else {
          tokenizer::Utf8StreamDecoder utf8_dec;
          std::string full_text;
          std::string finish = runner.generate_stream(
              prompt_ids, chat_req.max_tokens,
              [&](const std::vector<int32_t>& chunk) -> bool {
                const std::string fresh = runner.decode_token_chunk_utf8(chunk, utf8_dec);
                if (fresh.empty()) return true;
                auto sr = stop_matcher.push(fresh);
                full_text += sr.emit;
                return !sr.stopped;
              },
              gen_count, &metrics);
          if (!stop_matcher.stopped()) {
            const std::string utf8_tail = utf8_dec.flush();
            if (!utf8_tail.empty()) {
              auto sr = stop_matcher.push(utf8_tail);
              full_text += sr.emit;
            }
          }
          if (stop_matcher.stopped()) {
            finish = "stop";
          } else {
            full_text += stop_matcher.flush();
          }
          serve_send_json(
              cfd, 200, "OK",
              serve_sse::format_non_stream_completion(
                  cid, chat_req.model, full_text, finish, metrics));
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
