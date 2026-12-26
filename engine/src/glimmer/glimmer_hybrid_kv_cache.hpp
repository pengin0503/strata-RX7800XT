#pragma once

#include "glimmer_config.hpp"

#if defined(__has_include)
#if __has_include("strata/common/radix_cache_core.hpp")
#include "strata/common/radix_cache_core.hpp"
#else
#include "../../include/strata/common/radix_cache_core.hpp"
#endif
#else
#include "../../include/strata/common/radix_cache_core.hpp"
#endif

#if defined(__has_include)
#if __has_include("strata/quant/fp16.hpp")
#include "strata/quant/fp16.hpp"
#else
#include "../../include/strata/quant/fp16.hpp"
#endif
#else
#include "../../include/strata/quant/fp16.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>
#if defined(__has_include)
#if __has_include("strata/gfx1101/rdna3_external_wave3_adapt.hpp")
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif
#else
#include "../../include/strata/gfx1101/rdna3_external_wave3_adapt.hpp"
#endif

namespace strata::glimmer::kv {

// ============================================================================
// Hybrid KV Cache Constants (Muse Glimmer 1.5 30B + RX 7800 XT 64 MiB MALL)
// Unified with glimmer_rx7800xt_guard.hpp:
//   Control Vector 1.5 MiB + LoRA ping-pong 8.0 MiB + Global Sink 4.5 MiB +
//   SWA active 40.0 MiB + DFlash-2 scratch 8.0 MiB + Guard 2.0 MiB = 64.0 MiB
// ============================================================================
inline constexpr uint32_t kSwaGuardSlots = 32;  // >= DFlash-2 block_size (16)
inline constexpr uint32_t kSwaRingCapacity = GlimmerConfig::kSwaWindow + kSwaGuardSlots;  // 2080
inline constexpr uint32_t kGlobalPageTokens = 64;
inline constexpr uint32_t kQuantBlockElems = 32;
inline constexpr uint32_t kBlocksPerHead = GlimmerConfig::kHeadDim / kQuantBlockElems;  // 4

inline constexpr size_t kMallCapacityBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr size_t kMallControlVecBytes = 1536ULL * 1024ULL;       // 1.5 MiB
inline constexpr size_t kMallLoraPingPongBytes = 8ULL * 1024ULL * 1024ULL; // 8.0 MiB
inline constexpr size_t kMallGlobalSinkBytes = 4608ULL * 1024ULL;       // 4.5 MiB
inline constexpr size_t kMallSwaActiveBytes = 40ULL * 1024ULL * 1024ULL; // 40.0 MiB
inline constexpr size_t kMallDFlash2Bytes = 8ULL * 1024ULL * 1024ULL;   // 8.0 MiB
inline constexpr size_t kMallSystemMarginBytes = 2ULL * 1024ULL * 1024ULL; // 2.0 MiB guard
static_assert(kMallControlVecBytes + kMallLoraPingPongBytes + kMallGlobalSinkBytes +
                  kMallSwaActiveBytes + kMallDFlash2Bytes + kMallSystemMarginBytes ==
              kMallCapacityBytes);

// Quantized KV blocks (ggml compatible, strictly per-token along head_dim -> zero
// cross-token contamination on DFlash-2 rollback)
struct alignas(2) BlockQ4_0 {
  uint16_t d = 0;  // IEEE-754 FP16 delta
  uint8_t qs[kQuantBlockElems / 2]{};
};
static_assert(sizeof(BlockQ4_0) == 18);

struct alignas(2) BlockQ4_1 {
  uint16_t d = 0;  // IEEE-754 FP16 delta
  uint16_t m = 0;  // IEEE-754 FP16 min
  uint8_t qs[kQuantBlockElems / 2]{};
};
static_assert(sizeof(BlockQ4_1) == 20);

struct alignas(2) BlockQ8_0 {
  uint16_t d = 0;  // IEEE-754 FP16 scale
  int8_t qs[kQuantBlockElems]{};
};
static_assert(sizeof(BlockQ8_0) == 34);

enum class GlobalKvDtype : uint8_t { kQ4_1 = 0, kQ4_0 = 1, kQ8_0 = 2, kK8V4 = 3 };
enum class MemoryTier : uint8_t { kVramDevice = 0, kHostPinnedDdr5 = 1, kUnallocated = 2 };
enum class CachePolicyHint : uint8_t { kTemporalHotMall = 0, kStreamingNt = 1 };

[[nodiscard]] constexpr size_t global_block_bytes(GlobalKvDtype dt) noexcept {
  switch (dt) {
    case GlobalKvDtype::kQ4_1: return sizeof(BlockQ4_1);  // 20 B
    case GlobalKvDtype::kQ4_0: return sizeof(BlockQ4_0);  // 18 B
    case GlobalKvDtype::kQ8_0: return sizeof(BlockQ8_0);  // 34 B
    case GlobalKvDtype::kK8V4: return sizeof(BlockQ8_0) + sizeof(BlockQ4_0);  // 52 B (K+V pair)
  }
  return sizeof(BlockQ4_1);
}

[[nodiscard]] constexpr size_t global_bytes_per_tok_per_layer(GlobalKvDtype dt) noexcept {
  if (dt == GlobalKvDtype::kK8V4) {
    // Asymmetric K=Q8_0 (34 B) + V=Q4_0 (18 B) = 52 B per 32-elem KV block pair -> 416 B/tok/L
    return GlimmerConfig::kNumKvHeads * kBlocksPerHead * (sizeof(BlockQ8_0) + sizeof(BlockQ4_0));
  }
  return 2ULL * GlimmerConfig::kNumKvHeads * kBlocksPerHead * global_block_bytes(dt);
}

[[nodiscard]] constexpr size_t global_bytes_per_page_all_layers(GlobalKvDtype dt) noexcept {
  return uint64_t{GlimmerConfig::kNumGlobalLayers} * kGlobalPageTokens *
         global_bytes_per_tok_per_layer(dt);
}

inline constexpr size_t kSwaBytesPerTokPerLayer =
    2ULL * GlimmerConfig::kNumKvHeads * GlimmerConfig::kHeadDim * sizeof(uint16_t);  // 1024 B
inline constexpr size_t kSwaRingTotalBytes =
    uint64_t{GlimmerConfig::kNumSwaLayers} * kSwaRingCapacity * kSwaBytesPerTokPerLayer;  // 79.22 MiB

static_assert(kSwaBytesPerTokPerLayer == 1024);
static_assert(global_bytes_per_tok_per_layer(GlobalKvDtype::kQ4_1) == 320);
static_assert(global_bytes_per_tok_per_layer(GlobalKvDtype::kQ4_0) == 288);
static_assert(global_bytes_per_tok_per_layer(GlobalKvDtype::kQ8_0) == 544);
static_assert(global_bytes_per_page_all_layers(GlobalKvDtype::kQ4_1) == 266240);
static_assert(global_bytes_per_page_all_layers(GlobalKvDtype::kQ4_0) == 239616);
static_assert(global_bytes_per_page_all_layers(GlobalKvDtype::kQ8_0) == 452608);
static_assert(global_bytes_per_tok_per_layer(GlobalKvDtype::kK8V4) == 416);
static_assert(global_bytes_per_page_all_layers(GlobalKvDtype::kK8V4) == 346112);

// ============================================================================
// Per-Token Q4_1 / Q4_0 / Q8_0 Quantization & Dequantization (NaN/Inf Safe)
// ============================================================================
[[nodiscard]] inline float sanitize_finite(float v) noexcept {
  return std::isfinite(v) ? v : 0.0f;
}

inline void quantize_q4_1_block(const float* src32, BlockQ4_1& dst) noexcept {
  float mn = sanitize_finite(src32[0]);
  float mx = mn;
  for (uint32_t i = 1; i < kQuantBlockElems; ++i) {
    const float v = sanitize_finite(src32[i]);
    mn = std::min(mn, v);
    mx = std::max(mx, v);
  }
  const float mn_clamped = std::clamp(mn, -65504.0f, 65504.0f);
  const float d = std::min(sanitize_finite((mx - mn_clamped) / 15.0f), 8188.0f);
  dst.d = strata::quant::fp32_to_fp16(d);
  dst.m = strata::quant::fp32_to_fp16(mn_clamped);
  const float d_eff = sanitize_finite(strata::quant::fp16_to_fp32(dst.d));
  const float m_eff = sanitize_finite(strata::quant::fp16_to_fp32(dst.m));
  const float inv_d = (d_eff > 0.0f && std::isfinite(1.0f / d_eff)) ? (1.0f / d_eff) : 0.0f;
  for (uint32_t i = 0; i < 16; ++i) {
    const float v0 = std::clamp(sanitize_finite((sanitize_finite(src32[i]) - m_eff) * inv_d), 0.0f, 15.0f);
    const float v1 = std::clamp(sanitize_finite((sanitize_finite(src32[i + 16]) - m_eff) * inv_d), 0.0f, 15.0f);
    const uint32_t q0 = static_cast<uint32_t>(std::lround(v0));
    const uint32_t q1 = static_cast<uint32_t>(std::lround(v1));
    dst.qs[i] = static_cast<uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
  }
}

inline void dequantize_q4_1_block(const BlockQ4_1& src, float* dst32) noexcept {
  const float d = sanitize_finite(strata::quant::fp16_to_fp32(src.d));
  const float m = sanitize_finite(strata::quant::fp16_to_fp32(src.m));
  for (uint32_t i = 0; i < 16; ++i) {
    const uint8_t packed = src.qs[i];
    dst32[i] = sanitize_finite(static_cast<float>(packed & 0x0FU) * d + m);
    dst32[i + 16] = sanitize_finite(static_cast<float>((packed >> 4U) & 0x0FU) * d + m);
  }
}

inline void quantize_q4_0_block(const float* src32, BlockQ4_0& dst) noexcept {
  float amax = 0.0f;
  float vmax = 0.0f;
  for (uint32_t i = 0; i < kQuantBlockElems; ++i) {
    const float v = sanitize_finite(src32[i]);
    const float a = std::fabs(v);
    if (a > amax) {
      amax = a;
      vmax = v;
    }
  }
  const float d = std::clamp(vmax / -8.0f, -8188.0f, 8188.0f);
  dst.d = strata::quant::fp32_to_fp16(d);
  const float d_eff = strata::quant::fp16_to_fp32(dst.d);
  const float inv_d = (d_eff != 0.0f && std::isfinite(1.0f / d_eff)) ? (1.0f / d_eff) : 0.0f;
  for (uint32_t i = 0; i < 16; ++i) {
    const float v0 = std::clamp(sanitize_finite(src32[i]) * inv_d + 8.0f, 0.0f, 15.0f);
    const float v1 = std::clamp(sanitize_finite(src32[i + 16]) * inv_d + 8.0f, 0.0f, 15.0f);
    const uint32_t q0 = static_cast<uint32_t>(std::lround(v0));
    const uint32_t q1 = static_cast<uint32_t>(std::lround(v1));
    dst.qs[i] = static_cast<uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
  }
}

inline void dequantize_q4_0_block(const BlockQ4_0& src, float* dst32) noexcept {
  const float d = sanitize_finite(strata::quant::fp16_to_fp32(src.d));
  for (uint32_t i = 0; i < 16; ++i) {
    const uint8_t packed = src.qs[i];
    dst32[i] = sanitize_finite(static_cast<float>(static_cast<int>(packed & 0x0FU) - 8) * d);
    dst32[i + 16] = sanitize_finite(static_cast<float>(static_cast<int>((packed >> 4U) & 0x0FU) - 8) * d);
  }
}

inline void quantize_q8_0_block(const float* src32, BlockQ8_0& dst) noexcept {
  float amax = 0.0f;
  for (uint32_t i = 0; i < kQuantBlockElems; ++i) {
    amax = std::max(amax, std::fabs(sanitize_finite(src32[i])));
  }
  const float d = std::min(amax / 127.0f, 515.5f);  // 127 * 515.5 <= 65504 FP16 max
  dst.d = strata::quant::fp32_to_fp16(d);
  const float d_eff = strata::quant::fp16_to_fp32(dst.d);
  const float inv_d = (d_eff > 0.0f && std::isfinite(1.0f / d_eff)) ? (1.0f / d_eff) : 0.0f;
  for (uint32_t i = 0; i < kQuantBlockElems; ++i) {
    const float v = std::clamp(sanitize_finite(src32[i]) * inv_d, -127.0f, 127.0f);
    dst.qs[i] = static_cast<int8_t>(std::lround(v));
  }
}

inline void dequantize_q8_0_block(const BlockQ8_0& src, float* dst32) noexcept {
  const float d = sanitize_finite(strata::quant::fp16_to_fp32(src.d));
  for (uint32_t i = 0; i < kQuantBlockElems; ++i) {
    dst32[i] = sanitize_finite(static_cast<float>(src.qs[i]) * d);
  }
}

// ============================================================================
// RDNA3 64 MiB MALL Residency Budgeter (Unified with glimmer_rx7800xt_guard.hpp)
// ============================================================================
struct MallResidencyBudget {
  size_t total_mall_bytes = kMallCapacityBytes;
  size_t system_margin_bytes = kMallSystemMarginBytes;
  size_t control_vector_bytes = kMallControlVecBytes;
  size_t lora_ping_pong_bytes = kMallLoraPingPongBytes;
  size_t dflash2_working_bytes = kMallDFlash2Bytes;
  size_t pinned_hot_kv_bytes = 0;

  [[nodiscard]] constexpr size_t usable_bytes() const noexcept {
    return (total_mall_bytes > system_margin_bytes)
               ? (total_mall_bytes - system_margin_bytes)
               : 0;
  }

  [[nodiscard]] constexpr size_t max_hot_kv_bytes() const noexcept {
    const size_t u = usable_bytes();
    const size_t reserved = control_vector_bytes + lora_ping_pong_bytes + dflash2_working_bytes;
    return (u > reserved) ? (u - reserved) : 0;
  }

  [[nodiscard]] bool can_pin_page(GlobalKvDtype dt) const noexcept {
    const size_t cap = max_hot_kv_bytes();
    const size_t page_bytes = global_bytes_per_page_all_layers(dt);
    return pinned_hot_kv_bytes <= cap && page_bytes <= (cap - pinned_hot_kv_bytes);
  }
};

// ============================================================================
// Eviction-Safe SWA Ring Cursor (2048 window + 32 guard slots -> O(1) rollback)
// ============================================================================
struct SwaCursor {
  uint64_t committed_pos = 0;
  uint32_t write_idx = 0;
  uint32_t spec_pending = 0;

  [[nodiscard]] uint32_t active_window_len() const noexcept {
    return static_cast<uint32_t>(
        std::min<uint64_t>(committed_pos, GlimmerConfig::kSwaWindow));
  }

  [[nodiscard]] uint32_t window_start_slot() const noexcept {
    const uint32_t len = active_window_len();
    return (write_idx + kSwaRingCapacity - len) % kSwaRingCapacity;
  }

  [[nodiscard]] uint32_t spec_slot(uint32_t draft_offset) const noexcept {
    return (write_idx + draft_offset) % kSwaRingCapacity;
  }

  [[nodiscard]] bool can_speculate(uint32_t draft_len) const noexcept {
    return draft_len <= kSwaGuardSlots;
  }
};

using BlockId = uint32_t;
using PrefixHash = uint64_t;
inline constexpr BlockId kInvalidBlock = std::numeric_limits<BlockId>::max();

enum class BlockState : uint8_t {
  kFree = 0,
  kActiveWritable,
  kSpecProvisional,
  kSealedShared,
  kPinnedHotMall,
};

struct PhysicalBlockMeta {
  BlockId block_id = kInvalidBlock;
  MemoryTier tier = MemoryTier::kUnallocated;
  BlockState state = BlockState::kFree;
  CachePolicyHint cache_hint = CachePolicyHint::kStreamingNt;
  uint32_t ref_count = 0;
  uint32_t valid_tokens = 0;
  uint64_t last_use_tick = 0;
  PrefixHash prefix_hash = 0;
};

struct SpecRollbackToken {
  uint64_t committed_pos = 0;
  uint32_t swa_write_idx = 0;
  uint32_t global_page_count = 0;
  uint32_t global_tail_tokens = 0;
  uint32_t provisional_pages_added = 0;
  uint8_t draft_len = 0;
  bool active = false;
};

enum class EvictionMode : uint8_t {
  kDrop = 0,
  kDemoteToHost = 1,  // Wave s11p64: 0-SSD demotion to pinned DDR5 slab
};

struct HybridKvConfig {
  GlobalKvDtype global_dtype = GlobalKvDtype::kQ4_1;
  uint32_t max_vram_blocks = 2048;   // ~520 MiB VRAM @ 260 KiB/page (128K ctx)
  uint32_t max_host_blocks = 8192;   // Wave s11p64: up to 512K ctx in pinned DDR5 (~2.03 GiB Q4_1 / ~2.64 GiB K8V4)
  size_t dflash2_working_bytes = kMallDFlash2Bytes;  // 8 MiB unified with glimmer_rx7800xt_guard
  bool enable_prefix_cache = true;
  bool enable_host_backing = true;   // Wave s11p64: allocate pinned DDR5 tier backing
  EvictionMode eviction_mode = EvictionMode::kDemoteToHost;
  uint64_t host_budget_bytes = 0ULL; // 0 => derived from max_host_blocks * page_bytes
  // Wave s11p74: Hybrid SWA pool floor & lookahead drop guard (default ON)
  uint32_t target_concurrency = 1U;
  float min_swa_fraction = 0.15f;
  bool enable_swa_lookahead_drop_guard = true;
  uint32_t swa_lookahead_shift = 1U;
};

class HybridKvCacheManager {
 public:
  explicit HybridKvCacheManager(const HybridKvConfig& cfg = {}) : cfg_(cfg) {
    mall_budget_.dflash2_working_bytes = cfg.dflash2_working_bytes;
    // Guard against 32-bit overflow when computing total_blocks
    const uint64_t total_u64 =
        uint64_t{cfg.max_vram_blocks} + uint64_t{cfg.max_host_blocks};
    const uint64_t cap = std::min<uint64_t>(total_u64, 1ULL << 24U);
    const uint32_t vram_n = static_cast<uint32_t>(std::min<uint64_t>(cfg.max_vram_blocks, cap));
    const uint32_t host_n = static_cast<uint32_t>(cap - vram_n);

    blocks_.resize(static_cast<size_t>(vram_n) + host_n);
    free_vram_.reserve(vram_n);
    free_host_.reserve(host_n);
    for (uint32_t i = 0; i < vram_n; ++i) {
      blocks_[i].block_id = i;
      blocks_[i].tier = MemoryTier::kVramDevice;
      free_vram_.push_back(i);
    }
    for (uint32_t i = 0; i < host_n; ++i) {
      const uint32_t id = vram_n + i;
      blocks_[id].block_id = id;
      blocks_[id].tier = MemoryTier::kHostPinnedDdr5;
      free_host_.push_back(id);
    }
  }

  // Wave s11p74: Hybrid SWA/Full pool sizing delegating to ext_wave3::size_hybrid_pools.
  [[nodiscard]] ::strata::gfx1101::ext_wave3::HybridPoolSizing compute_hybrid_pool_sizing(
      uint64_t swa_bytes_per_req, uint64_t total_budget_bytes) const noexcept {
    const uint32_t conc = std::max<uint32_t>(cfg_.target_concurrency, 1U);
    return ::strata::gfx1101::ext_wave3::size_hybrid_pools(
        total_budget_bytes, conc, swa_bytes_per_req, cfg_.min_swa_fraction);
  }

  // Wave s11p74: SWA lookahead drop guard delegating to ext_wave3::should_cache_swa_block.
  [[nodiscard]] bool should_cache_swa_block_for_seq(
      uint32_t block_end_token, uint32_t seq_len,
      uint32_t swa_window = GlimmerConfig::kSwaWindow) const noexcept {
    if (!cfg_.enable_swa_lookahead_drop_guard) return true;
    return ::strata::gfx1101::ext_wave3::should_cache_swa_block(
        block_end_token, seq_len, swa_window, cfg_.swa_lookahead_shift);
  }

  [[nodiscard]] static PrefixHash hash_page_tokens(PrefixHash parent_hash,
                                                   std::span<const int32_t> tokens,
                                                   GlobalKvDtype dtype,
                                                   uint64_t lora_epoch = 0ULL) noexcept {
    const uint64_t salt = (dtype == GlobalKvDtype::kQ4_1)   ? 0x51345F31ULL
                          : (dtype == GlobalKvDtype::kQ4_0) ? 0x51345F30ULL
                          : (dtype == GlobalKvDtype::kK8V4) ? 0x4B385634ULL
                                                            : 0x51385F30ULL;
    const uint64_t epoch_salt = strata::common::splitmix64_mix(lora_epoch ^ 0x4C6F5241ULL);
    const uint64_t seed = strata::common::splitmix64_mix(parent_hash ^ salt ^ epoch_salt);
    return strata::common::splitmix64_mix(
        seed ^ strata::common::hash_token_chunk_splitmix64(tokens.data(), tokens.size()));
  }

  // Matches longest cached prefix of full 64-token pages on a fresh sequence only.
  [[nodiscard]] uint32_t attach_cached_prefix(std::span<const int32_t> prompt_tokens) {
    if (!cfg_.enable_prefix_cache || !page_table_.empty() || committed_pos_ != 0ULL) return 0;
    const size_t full_pages = prompt_tokens.size() / kGlobalPageTokens;
    PrefixHash h = 0;
    uint32_t matched_pages = 0;
    for (size_t p = 0; p < full_pages; ++p) {
      const auto chunk = prompt_tokens.subspan(p * kGlobalPageTokens, kGlobalPageTokens);
      h = hash_page_tokens(h, chunk, cfg_.global_dtype, lora_epoch_);
      auto it = prefix_index_.find(h);
      if (it == prefix_index_.end()) break;
      const BlockId bid = it->second;
      if (bid >= blocks_.size()) break;
      auto& meta = blocks_[bid];
      ++meta.ref_count;
      const uint64_t old_tick = meta.last_use_tick;
      meta.last_use_tick = ++lru_tick_;
      prefix_lru_.update_tick(old_tick, meta.last_use_tick, bid);
      page_table_.push_back(bid);
      last_sealed_hash_ = h;
      ++matched_pages;
    }
    const uint64_t matched_tokens = uint64_t{matched_pages} * kGlobalPageTokens;
    swa_.committed_pos = matched_tokens;
    swa_.write_idx = static_cast<uint32_t>(matched_tokens % kSwaRingCapacity);
    committed_pos_ = matched_tokens;
    return matched_pages;
  }

  // Detaches the active sequence from its pages while retaining sealed pages in the prefix cache
  // (ref_count drops to 0 so unreferenced sealed pages become safely evictable without aliasing).
  void detach_active_sequence() noexcept {
    for (BlockId bid : page_table_) {
      if (bid >= blocks_.size()) continue;
      auto& meta = blocks_[bid];
      if (meta.ref_count > 0U) --meta.ref_count;
      if (meta.ref_count == 0U) {
        // Wave s11p39: Release MALL hot pin even for sealed prefix pages once unreferenced
        // so long conversations cannot permanently leak 64 MiB MALL pin quota.
        if (meta.state == BlockState::kPinnedHotMall) unpin_hot_page_mall(bid);
        if (meta.prefix_hash == 0ULL) {
          meta.state = BlockState::kFree;
        meta.valid_tokens = 0;
        if (meta.tier == MemoryTier::kVramDevice) {
          free_vram_.push_back(bid);
        } else if (meta.tier == MemoryTier::kHostPinnedDdr5) {
          free_host_.push_back(bid);
        }
        }
      }
    }
    page_table_.clear();
    tail_tokens_buf_.clear();
    swa_ = SwaCursor{};
    committed_pos_ = 0;
    last_sealed_hash_ = 0;
    spec_active_ = false;
    tail_hash_dirty_ = false;
  }

  // Evicts the least-recently-used unreferenced sealed prefix page via strata::common::LruLeafIndex.
  // Pages still referenced by an active sequence (ref_count > 0) are NEVER evicted to prevent aliasing.
  [[nodiscard]] bool evict_oldest_prefix_page() {
    // Wave s11p39: Avoid head-of-line eviction stall when the oldest prefix page is still
    // referenced (ref_count > 0): bump its tick to the back of LRU and check the next candidate.
    const size_t max_probes = prefix_lru_.size();
    uint64_t tick = 0ULL;
    BlockId bid = kInvalidBlock;
    bool found = false;
    for (size_t probe = 0; probe < max_probes; ++probe) {
      const auto oldest = prefix_lru_.oldest();
      if (!oldest.has_value()) return false;
      const uint64_t cand_tick = oldest->first;
      const BlockId cand_bid = static_cast<BlockId>(oldest->second);
      if (cand_bid >= blocks_.size()) return false;
      auto& cand_meta = blocks_[cand_bid];
      if (cand_meta.ref_count == 0U) {
        tick = cand_tick;
        bid = cand_bid;
        found = true;
        break;
      }
      prefix_lru_.erase(cand_tick, cand_bid);
      cand_meta.last_use_tick = ++lru_tick_;
      prefix_lru_.insert(cand_meta.last_use_tick, cand_bid);
    }
    if (!found) return false;
    auto& meta = blocks_[bid];
    prefix_lru_.erase(tick, bid);
    if (meta.prefix_hash != 0ULL) {
      prefix_index_.erase(meta.prefix_hash);
    }
    if (meta.state == BlockState::kPinnedHotMall) {
      unpin_hot_page_mall(bid);
    }
    meta.state = BlockState::kFree;
    meta.ref_count = 0;
    meta.valid_tokens = 0;
    meta.prefix_hash = 0;
    if (meta.tier == MemoryTier::kVramDevice) {
      free_vram_.push_back(bid);
    } else if (meta.tier == MemoryTier::kHostPinnedDdr5) {
      free_host_.push_back(bid);
    }
    return true;
  }

  bool append_committed_tokens(std::span<const int32_t> tokens) {
    for (int32_t tok : tokens) {
      if (page_table_.empty() ||
          blocks_[page_table_.back()].valid_tokens == kGlobalPageTokens ||
          blocks_[page_table_.back()].state >= BlockState::kSealedShared) {
        const BlockId bid = allocate_block(BlockState::kActiveWritable);
        if (bid == kInvalidBlock) return false;
        page_table_.push_back(bid);
      }
      auto& tail = blocks_[page_table_.back()];
      ++tail.valid_tokens;
      tail.last_use_tick = ++lru_tick_;
      tail_tokens_buf_.push_back(tok);

      ++committed_pos_;
      ++swa_.committed_pos;
      swa_.write_idx = (swa_.write_idx + 1U) % kSwaRingCapacity;

      if (tail.valid_tokens == kGlobalPageTokens) {
        seal_tail_page(tail);
      }
    }
    return true;
  }

  [[nodiscard]] std::optional<SpecRollbackToken> begin_speculation(uint8_t draft_len) {
    if (draft_len == 0 || !swa_.can_speculate(draft_len) || spec_active_) {
      return std::nullopt;
    }
    SpecRollbackToken tok{};
    tok.committed_pos = committed_pos_;
    tok.swa_write_idx = swa_.write_idx;
    tok.global_page_count = static_cast<uint32_t>(page_table_.size());
    tok.global_tail_tokens =
        page_table_.empty() ? 0U : blocks_[page_table_.back()].valid_tokens;
    tok.draft_len = draft_len;
    tok.active = true;

    const uint32_t rem_in_tail =
        page_table_.empty() ? 0U : (kGlobalPageTokens - blocks_[page_table_.back()].valid_tokens);
    if (draft_len > rem_in_tail) {
      const BlockId prov = allocate_block(BlockState::kSpecProvisional);
      if (prov == kInvalidBlock) return std::nullopt;
      page_table_.push_back(prov);
      tok.provisional_pages_added = 1;
    }

    swa_.spec_pending = draft_len;
    spec_active_ = true;
    return tok;
  }

  void commit_speculation(const SpecRollbackToken& tok,
                          uint8_t accepted_count,
                          std::span<const int32_t> accepted_tokens = {}) {
    if (!spec_active_ || !tok.active) return;
    const uint8_t keep = std::min(accepted_count, tok.draft_len);

    swa_.committed_pos = tok.committed_pos + keep;
    swa_.write_idx = (tok.swa_write_idx + keep) % kSwaRingCapacity;
    swa_.spec_pending = 0;
    committed_pos_ = tok.committed_pos + keep;

    const uint32_t base_pages = tok.global_page_count;
    if (base_pages > page_table_.size()) {
      spec_active_ = false;
      swa_.spec_pending = 0;
      return;
    }
    const uint32_t base_tail = tok.global_tail_tokens;
    const uint32_t needed_in_provisional =
        (base_pages > 0 && base_tail < kGlobalPageTokens)
            ? (keep > (kGlobalPageTokens - base_tail) ? (keep - (kGlobalPageTokens - base_tail)) : 0U)
            : keep;

    if (tok.provisional_pages_added > 0 && page_table_.size() > base_pages) {
      const BlockId prov_id = page_table_.back();
      if (needed_in_provisional == 0) {
        page_table_.pop_back();
        free_block(prov_id);
      } else {
        blocks_[prov_id].state = BlockState::kActiveWritable;
        blocks_[prov_id].valid_tokens = needed_in_provisional;
      }
    }
    if (base_pages > 0 && base_pages <= page_table_.size() && base_tail < kGlobalPageTokens) {
      const uint32_t add_to_base = std::min<uint32_t>(keep, kGlobalPageTokens - base_tail);
      blocks_[page_table_[base_pages - 1]].valid_tokens = base_tail + add_to_base;
    }

    // Keep tail_tokens_buf_ synchronized; invalidate partial hash buffer if tokens omitted
    if (accepted_tokens.size() >= keep) {
      for (size_t i = 0; i < keep; ++i) {
        tail_tokens_buf_.push_back(accepted_tokens[i]);
        if (tail_tokens_buf_.size() == kGlobalPageTokens && !page_table_.empty()) {
          const size_t sealed_idx = (needed_in_provisional > 0 && base_pages > 0)
                                        ? (base_pages - 1)
                                        : (page_table_.size() - 1);
          auto& target_blk = blocks_[page_table_[sealed_idx]];
          if (target_blk.state != BlockState::kSealedShared &&
              target_blk.state != BlockState::kPinnedHotMall) {
            seal_tail_page(target_blk);
          } else {
            tail_tokens_buf_.clear();
          }
        }
      }
    } else if (keep > 0) {
      tail_tokens_buf_.clear();
      tail_hash_dirty_ = true;
    }
    spec_active_ = false;
  }

  bool pin_hot_page_mall(BlockId bid) {
    if (bid >= blocks_.size()) return false;
    auto& m = blocks_[bid];
    if (m.state == BlockState::kPinnedHotMall) return true;
    if (!mall_budget_.can_pin_page(cfg_.global_dtype)) return false;
    m.state = BlockState::kPinnedHotMall;
    m.cache_hint = CachePolicyHint::kTemporalHotMall;
    mall_budget_.pinned_hot_kv_bytes += global_bytes_per_page_all_layers(cfg_.global_dtype);
    return true;
  }

  void unpin_hot_page_mall(BlockId bid) {
    if (bid >= blocks_.size()) return;
    auto& m = blocks_[bid];
    if (m.state != BlockState::kPinnedHotMall) return;
    m.state = BlockState::kSealedShared;
    m.cache_hint = CachePolicyHint::kStreamingNt;
    const size_t page_b = global_bytes_per_page_all_layers(cfg_.global_dtype);
    mall_budget_.pinned_hot_kv_bytes =
        (mall_budget_.pinned_hot_kv_bytes >= page_b) ? (mall_budget_.pinned_hot_kv_bytes - page_b) : 0;
  }

  [[nodiscard]] const SwaCursor& swa_cursor() const noexcept { return swa_; }
  [[nodiscard]] uint64_t committed_pos() const noexcept { return committed_pos_; }
  [[nodiscard]] size_t global_page_count() const noexcept { return page_table_.size(); }
  [[nodiscard]] size_t cached_prefix_count() const noexcept { return prefix_lru_.size(); }
  [[nodiscard]] const MallResidencyBudget& mall_budget() const noexcept { return mall_budget_; }
  [[nodiscard]] size_t free_vram_blocks() const noexcept { return free_vram_.size(); }
  [[nodiscard]] size_t free_host_blocks() const noexcept { return free_host_.size(); }
  void set_lora_epoch(uint64_t epoch) noexcept { lora_epoch_ = epoch; }
  [[nodiscard]] uint64_t lora_epoch() const noexcept { return lora_epoch_; }

  [[nodiscard]] CachePolicyHint cache_hint(BlockId bid) const noexcept {
    return (bid < blocks_.size()) ? blocks_[bid].cache_hint : CachePolicyHint::kStreamingNt;
  }

 private:
  uint64_t lora_epoch_ = 0ULL;

  BlockId allocate_block(BlockState state) {
    if (free_vram_.empty() && free_host_.empty()) {
      (void)evict_oldest_prefix_page();
    }
    BlockId bid = kInvalidBlock;
    if (!free_vram_.empty()) {
      bid = free_vram_.back();
      free_vram_.pop_back();
    } else if (!free_host_.empty()) {
      bid = free_host_.back();
      free_host_.pop_back();
    } else {
      return kInvalidBlock;
    }
    auto& m = blocks_[bid];
    m.state = state;
    m.ref_count = 1;
    m.valid_tokens = 0;
    m.prefix_hash = 0;
    m.cache_hint = CachePolicyHint::kStreamingNt;
    m.last_use_tick = ++lru_tick_;
    return bid;
  }

  void free_block(BlockId bid) {
    if (bid >= blocks_.size()) return;
    auto& m = blocks_[bid];
    if (m.ref_count > 1U) {
      --m.ref_count;
      return;
    }
    if (m.state == BlockState::kPinnedHotMall) {
      unpin_hot_page_mall(bid);
    }
    if (m.prefix_hash != 0ULL) {
      prefix_lru_.erase(m.last_use_tick, bid);
      prefix_index_.erase(m.prefix_hash);
    }
    m.state = BlockState::kFree;
    m.ref_count = 0;
    m.valid_tokens = 0;
    m.prefix_hash = 0;
    if (m.tier == MemoryTier::kVramDevice) {
      free_vram_.push_back(bid);
    } else if (m.tier == MemoryTier::kHostPinnedDdr5) {
      free_host_.push_back(bid);
    }
  }

  void seal_tail_page(PhysicalBlockMeta& meta) {
    if (!tail_hash_dirty_ && tail_tokens_buf_.size() == kGlobalPageTokens &&
        cfg_.enable_prefix_cache) {
      const PrefixHash h = hash_page_tokens(last_sealed_hash_, tail_tokens_buf_, cfg_.global_dtype, lora_epoch_);
      if (prefix_index_.find(h) == prefix_index_.end()) {
        meta.prefix_hash = h;
        meta.state = BlockState::kSealedShared;
        prefix_index_[h] = meta.block_id;
        prefix_lru_.insert(meta.last_use_tick, meta.block_id);
      }
      last_sealed_hash_ = h;
      if (page_table_.size() == 1) {
        (void)pin_hot_page_mall(meta.block_id);
      }
    }
    tail_tokens_buf_.clear();
    tail_hash_dirty_ = false;
  }

  HybridKvConfig cfg_;
  MallResidencyBudget mall_budget_;
  std::vector<PhysicalBlockMeta> blocks_;
  std::vector<BlockId> free_vram_;
  std::vector<BlockId> free_host_;
  std::vector<BlockId> page_table_;
  std::unordered_map<PrefixHash, BlockId> prefix_index_;
  strata::common::LruLeafIndex prefix_lru_;
  std::vector<int32_t> tail_tokens_buf_;
  SwaCursor swa_{};
  uint64_t committed_pos_ = 0;
  PrefixHash last_sealed_hash_ = 0;
  uint64_t lru_tick_ = 0;
  bool spec_active_ = false;
  bool tail_hash_dirty_ = false;
};

// ============================================================================
// Checksummed Binary Global KV Prefix Snapshot (uint64_t offsets > 4 GiB safe)
// ============================================================================
inline constexpr uint32_t kPrefixSnapshotMagic = 0x5053564BU;  // "KVSP"
inline constexpr uint32_t kPrefixSnapshotVersion = 1U;

struct PrefixSnapshotEntry {
  PrefixHash prefix_hash = 0ULL;
  uint64_t payload_offset = 0ULL;  // 64-bit offset (> 4 GiB safe)
  uint64_t payload_bytes = 0ULL;
  uint32_t valid_tokens = 0U;
  uint32_t reserved = 0U;
};

struct PrefixSnapshot {
  GlobalKvDtype dtype = GlobalKvDtype::kQ8_0;
  uint32_t num_global_layers = GlimmerConfig::kNumGlobalLayers;
  std::vector<PrefixSnapshotEntry> entries;
  std::vector<uint8_t> payload;
};

[[nodiscard]] inline uint64_t fnv1a_64_bytes(std::span<const uint8_t> data) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (uint8_t b : data) {
    h ^= static_cast<uint64_t>(b);
    h *= 1099511628211ULL;
  }
  return h;
}

[[nodiscard]] inline std::vector<uint8_t> serialize_prefix_snapshot(const PrefixSnapshot& snap) {
  std::vector<uint8_t> out;
  auto push_pod = [&](const auto& v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    out.insert(out.end(), p, p + sizeof(v));
  };
  const uint32_t magic = kPrefixSnapshotMagic;
  const uint32_t ver = kPrefixSnapshotVersion;
  const uint32_t dtype_u32 = static_cast<uint32_t>(snap.dtype);
  const uint32_t nlayers = snap.num_global_layers;
  const uint64_t entry_count = static_cast<uint64_t>(snap.entries.size());
  const uint64_t payload_size = static_cast<uint64_t>(snap.payload.size());
  const uint64_t checksum = fnv1a_64_bytes(snap.payload);

  push_pod(magic);
  push_pod(ver);
  push_pod(dtype_u32);
  push_pod(nlayers);
  push_pod(entry_count);
  push_pod(payload_size);
  push_pod(checksum);

  for (const auto& e : snap.entries) {
    push_pod(e.prefix_hash);
    push_pod(e.payload_offset);
    push_pod(e.payload_bytes);
    push_pod(e.valid_tokens);
    push_pod(e.reserved);
  }
  out.insert(out.end(), snap.payload.begin(), snap.payload.end());
  return out;
}

[[nodiscard]] inline bool validate_and_load_prefix_snapshot(
    std::span<const uint8_t> blob,
    GlobalKvDtype expected_dtype,
    PrefixSnapshot& out) {
  out = PrefixSnapshot{};
  constexpr size_t kHdrBytes = 4U * sizeof(uint32_t) + 3U * sizeof(uint64_t);  // 40 B
  constexpr size_t kEntryBytes = 3U * sizeof(uint64_t) + 2U * sizeof(uint32_t);  // 32 B
  if (blob.size() < kHdrBytes) return false;

  size_t off = 0U;
  auto read_pod = [&](auto& v) -> bool {
    if (off + sizeof(v) > blob.size()) return false;
    std::memcpy(&v, blob.data() + off, sizeof(v));
    off += sizeof(v);
    return true;
  };

  uint32_t magic = 0U, ver = 0U, dtype_u32 = 0U, nlayers = 0U;
  uint64_t entry_count = 0ULL, payload_size = 0ULL, expected_checksum = 0ULL;
  if (!read_pod(magic) || !read_pod(ver) || !read_pod(dtype_u32) || !read_pod(nlayers) ||
      !read_pod(entry_count) || !read_pod(payload_size) || !read_pod(expected_checksum)) {
    return false;
  }
  if (magic != kPrefixSnapshotMagic || ver != kPrefixSnapshotVersion) return false;
  if (dtype_u32 != static_cast<uint32_t>(expected_dtype)) return false;
  if (nlayers != GlimmerConfig::kNumGlobalLayers) return false;
  if (entry_count > (1ULL << 20U)) return false;

  const uint64_t table_bytes = entry_count * kEntryBytes;
  if (table_bytes > blob.size() - off) return false;
  if (payload_size != (blob.size() - off - table_bytes)) return false;

  out.dtype = expected_dtype;
  out.num_global_layers = nlayers;
  out.entries.reserve(static_cast<size_t>(entry_count));
  for (uint64_t i = 0; i < entry_count; ++i) {
    PrefixSnapshotEntry e{};
    if (!read_pod(e.prefix_hash) || !read_pod(e.payload_offset) || !read_pod(e.payload_bytes) ||
        !read_pod(e.valid_tokens) || !read_pod(e.reserved)) {
      return false;
    }
    if (e.payload_offset > payload_size || e.payload_bytes > payload_size - e.payload_offset) {
      return false;
    }
    out.entries.push_back(e);
  }

  const auto payload_span = blob.subspan(off, static_cast<size_t>(payload_size));
  if (fnv1a_64_bytes(payload_span) != expected_checksum) return false;
  out.payload.assign(payload_span.begin(), payload_span.end());
  return true;
}


// ============================================================================
// Wave s11p65: 32 GiB DDR5 Pinned Global KV Backing + 2-Slot VRAM Staging Ring
// Host-only compilation safe (opaque stream/event handles, strict 0-SSD).
// ============================================================================
inline constexpr uint64_t kDdr5TargetRamBytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDdr5OsReserveBytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDdr5DefaultSlabCap = 8ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kStagingRingSlots = 2U;

enum class DmaDirection : uint8_t { kNone = 0, kHostToDevice = 1, kDeviceToHost = 2 };

struct Ddr5RamBudgetInputs {
  uint64_t total_ram_bytes = kDdr5TargetRamBytes;
  uint64_t os_reserve_bytes = kDdr5OsReserveBytes;
  uint64_t pcache_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t vision_loan_bytes = 1664299827ULL;
  uint64_t dflash2_loan_bytes = 1589137900ULL;
  uint64_t extra_pinned_bytes = 0ULL;

  [[nodiscard]] constexpr uint64_t fixed_overhead_bytes() const noexcept {
    return os_reserve_bytes + pcache_bytes + vision_loan_bytes +
           dflash2_loan_bytes + extra_pinned_bytes;
  }

  [[nodiscard]] constexpr uint64_t available_for_kv_bytes() const noexcept {
    const uint64_t fixed = fixed_overhead_bytes();
    return (total_ram_bytes > fixed) ? (total_ram_bytes - fixed) : 0ULL;
  }
};

struct StagingSlotDesc {
  void* d_ptr = nullptr;
  void* ev_ready = nullptr;
  uint64_t host_offset = 0ULL;
  uint32_t page_begin = 0U;
  uint32_t page_count = 0U;
  DmaDirection pending_dir = DmaDirection::kNone;
  bool in_flight = false;
};

struct PinnedHostGlobalKvTier {
  void* h_slab_pinned = nullptr;
  uint64_t slab_bytes = 0ULL;
  uint64_t cap_bytes = kDdr5DefaultSlabCap;
  uint32_t max_pages = 0U;
  GlobalKvDtype dtype = GlobalKvDtype::kK8V4;

  std::array<StagingSlotDesc, kStagingRingSlots> ring{};
  uint32_t ring_slot_pages = 64U;
  uint64_t ring_slot_bytes = 0ULL;
  uint32_t next_slot = 0U;

  void* dma_stream = nullptr;
  bool zero_ssd_enforced = true;
  bool in_hip_graph_capture = false;

  [[nodiscard]] constexpr bool can_fit_in_ram(const Ddr5RamBudgetInputs& in) const noexcept {
    return zero_ssd_enforced &&
           slab_bytes <= cap_bytes &&
           slab_bytes <= in.available_for_kv_bytes();
  }

  [[nodiscard]] constexpr bool can_issue_async_dma() const noexcept {
    return !in_hip_graph_capture &&
           h_slab_pinned != nullptr &&
           dma_stream != nullptr &&
           ring_slot_bytes > 0ULL;
  }

  [[nodiscard]] constexpr bool allow_hip_graph_capture() const noexcept {
    return !ring[0].in_flight && !ring[1].in_flight && !in_hip_graph_capture;
  }

  [[nodiscard]] constexpr uint64_t page_offset_bytes(uint32_t host_page_idx) const noexcept {
    return static_cast<uint64_t>(host_page_idx) * global_bytes_per_page_all_layers(dtype);
  }

  [[nodiscard]] constexpr uint32_t advance_ring_slot() noexcept {
    const uint32_t s = next_slot;
    next_slot = (next_slot + 1U) % kStagingRingSlots;
    return s;
  }

  [[nodiscard]] static constexpr uint64_t clamped_slab_bytes(
      GlobalKvDtype dt,
      uint32_t requested_pages,
      const Ddr5RamBudgetInputs& in,
      uint64_t hard_cap = kDdr5DefaultSlabCap) noexcept {
    const uint64_t page_b = global_bytes_per_page_all_layers(dt);
    const uint64_t req_b = static_cast<uint64_t>(requested_pages) * page_b;
    const uint64_t avail = in.available_for_kv_bytes();
    const uint64_t lim = (hard_cap < avail) ? hard_cap : avail;
    return (req_b <= lim) ? req_b : (lim / page_b) * page_b;
  }
};

static_assert(8192ULL * global_bytes_per_page_all_layers(GlobalKvDtype::kQ8_0) == 3707764736ULL);
static_assert(8192ULL * global_bytes_per_page_all_layers(GlobalKvDtype::kK8V4) == 2835349504ULL);
static_assert(8192ULL * global_bytes_per_page_all_layers(GlobalKvDtype::kQ4_1) == 2181038080ULL);
static_assert(8192ULL * global_bytes_per_page_all_layers(GlobalKvDtype::kQ4_0) == 1962934272ULL);
static_assert(PinnedHostGlobalKvTier::clamped_slab_bytes(
                  GlobalKvDtype::kQ8_0, 8192U, Ddr5RamBudgetInputs{}) == 3707764736ULL);
static_assert(PinnedHostGlobalKvTier::clamped_slab_bytes(
                  GlobalKvDtype::kK8V4, 8192U, Ddr5RamBudgetInputs{}) == 2835349504ULL);

}  // namespace strata::glimmer::kv
