#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — HIP Graph Capture & Zero-Sync Decode Plan (gfx1101)
//
// Directly reuses Strata core/hip headers without modifying engine/include/strata/:
//   - strata/core/hip_graph_bucket_planner.hpp    (LRU shape cache, VRAM cap)
//   - strata/core/r21_hip_graph_supernode_plan.hpp (52-layer DMA-split super-nodes)
//   - strata/core/zero_sync_decode.hpp            (DeviceDecodeRing, stop tokens)
//   - kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh (DecodeStepParams, AQL)
//
// Zero-Recapture Hot-Toggle Design:
//   - /v1/adapters mutations (enabled, scale, layer_start, layer_end) NEVER alter
//     HipGraphBucketRequest::active_lora_hash (which stays pinned to
//     kIndirectAdapterTopologyHash ^ slab_binding_epoch).
//   - Instead, host builds a 64B-aligned DeviceAdapterStateBlock (cvec + 4 LoRA
//     slots + DecodeStepParams) and issues a single stream-ordered async H2D copy
//     ahead of hipGraphLaunch when adapter_epoch changes.
//   - Only binding/unbinding a new GGUF adapter slab triggers on_slab_rebind().
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_control_vector.hpp"
#include "glimmer_lora_adapter.hpp"
#include "glimmer_rx7800xt_guard.hpp"

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#endif
#include "strata/core/hip_graph_bucket_planner.hpp"
#include "strata/core/r21_hip_graph_supernode_plan.hpp"
#include "strata/core/zero_sync_decode.hpp"
#include "kernels/hip/gfx1101_hip_graph_aql_dispatch.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace strata::glimmer::graph {

inline constexpr uint32_t kGlimmerLayers = GlimmerConfig::kNumLayers;              // 52
inline constexpr uint32_t kGlimmerSwaLayers = GlimmerConfig::kNumSwaLayers;        // 39
inline constexpr uint32_t kGlimmerGlobalLayers = GlimmerConfig::kNumGlobalLayers;  // 13
inline constexpr uint32_t kDFlash2VerifyBatch = DFlash2Config::kBlockSize;         // 16

inline constexpr uint8_t kSpecModeDecodeM1 = 0u;
inline constexpr uint8_t kSpecModeDFlash2VerifyM16 = 2u;

// Constant topology sentinel so /v1/adapters scale/enabled/layer_range toggles
// never cause HIP Graph cache misses or recapture.
inline constexpr uint64_t kIndirectAdapterTopologyHash = 0x474C494D4D455249ULL;  // "GLIMMERI"

inline constexpr uint32_t kDecodeOpsPerLayer = 10u;
inline constexpr uint32_t kDFlash2OpsPerLayer = 12u;
inline constexpr uint32_t kHeadTailOps = 8u;

static_assert(kGlimmerLayers <= 64u,
              "52 Glimmer layers must fit in 64-bit cold_dma_mask / layer_mask");
static_assert(kDFlash2VerifyBatch == GlimmerConfig::kWmmaM,
              "DFlash-2 verify batch must match RDNA3 WMMA M=16 tile");

// 7-bucket Global KV ladder covering up to 256K context (39 SWA layers are fixed-4096 ring invariant)
inline constexpr std::array<uint32_t, 7> kGlimmerGlobalKvBuckets = {
    4096u, 8192u, 16384u, 32768u, 65536u, 131072u, 262144u};
// 5 WMMA-aligned decode/verify widths (draft_len in {0, 4, 7, 11, 15}) -> 5 x 7 = 35 graphs
inline constexpr std::array<uint32_t, 5> kGlimmerGraphWidths = {1u, 5u, 8u, 12u, 16u};

struct GlimmerGraphPoolKey {
  uint32_t width_m = 1u;          // {1, 5, 8, 12, 16}
  uint32_t kv_bucket = 4096u;     // kGlimmerGlobalKvBuckets
  uint64_t slab_binding_epoch = 0ULL;
  bool operator==(const GlimmerGraphPoolKey&) const noexcept = default;
};

// Compact 128-byte (2 cache lines) per-step device state uploaded via single hipMemcpyAsync
// before hipGraphLaunch for zero-recapture decode + hot-toggle + DFlash-2 hook capture.
struct alignas(64) GlimmerDeviceStateBlock {
  uint64_t adapter_epoch = 0ULL;
  uint32_t token_pos = 0u;
  uint32_t kv_write_slot = 0u;
  uint32_t swa_write_slot = 0u;
  uint32_t active_batch_m = 1u;
  uint32_t cvec_enabled = 0u;
  float cvec_scale = 0.0f;
  uint32_t cvec_layer_start = 1u;
  uint32_t cvec_layer_end = kGlimmerLayers - 1u;
  uint64_t cvec_layer_mask = 0ULL;
  uint32_t cvec_mode = 0u;
  uint32_t lora_enabled_mask = 0u;
  float lora_scales[lora::kMaxActiveAdapters]{};
  uint64_t lora_slab_addrs[lora::kMaxActiveAdapters]{};
  uint32_t hook_ring_slot = 0u;
  uint32_t stop_bloom_mask = (1u << (GlimmerConfig::kEosTokenId & 31u)) |
                             (1u << (GlimmerConfig::kEotTokenId & 31u));
  uint32_t reserved[4]{};
};
static_assert(sizeof(GlimmerDeviceStateBlock) == 128u);
static_assert(alignof(GlimmerDeviceStateBlock) == 64u);
static_assert(std::is_standard_layout_v<GlimmerDeviceStateBlock>);
// Verify stop-token Bloom mask includes 200001 (bit 1) and 200008 (bit 8), excludes 200007 (bit 7)
static_assert(((1u << (GlimmerConfig::kEosTokenId & 31u)) & (1u << 1u)) != 0u);
static_assert(((1u << (GlimmerConfig::kEotTokenId & 31u)) & (1u << 8u)) != 0u);
static_assert((((1u << (GlimmerConfig::kEosTokenId & 31u)) |
                (1u << (GlimmerConfig::kEotTokenId & 31u))) &
               (1u << (GlimmerConfig::kEomTokenId & 31u))) == 0u);

// ---------------------------------------------------------------------------
// Device-Side Indirection Descriptor (Zero-Recapture Hot-Toggle)
// ---------------------------------------------------------------------------
struct alignas(64) DeviceLoraSlotState {
  uint32_t enabled = 0u;
  float effective_scale = 0.0f;
  uint32_t layer_start = 0u;
  uint32_t layer_end = kGlimmerLayers - 1u;
  uint64_t layer_mask = 0ULL;
  uint64_t slab_base_addr = 0ULL;
  uint32_t rank = 0u;
  uint8_t proj_mask = 0u;
  uint8_t dtype = 0u;
  uint16_t reserved0 = 0u;
  uint32_t reserved1[6]{};
};
static_assert(sizeof(DeviceLoraSlotState) == 64u);
static_assert(alignof(DeviceLoraSlotState) == 64u);

struct alignas(64) DeviceAdapterStateBlock {
  uint64_t adapter_epoch = 0ULL;
  uint32_t active_lora_count = 0u;
  uint32_t flags = 0u;
  uint64_t reserved_hdr[6]{};

  cvec::DeviceControlState cvec{};  // 64 B
  std::array<DeviceLoraSlotState, lora::kMaxActiveAdapters> lora_slots{};  // 4 * 64 B = 256 B
  gfx1101::dispatch::DecodeStepParams step{};  // 64 B
};
static_assert(alignof(DeviceAdapterStateBlock) == 64u);
static_assert(std::is_standard_layout_v<DeviceAdapterStateBlock>);

[[nodiscard]] inline DeviceAdapterStateBlock build_device_adapter_state(
    uint64_t adapter_epoch,
    const cvec::ControlVectorRuntime* cvec_rt,
    const lora::LoraAdapterStack* lora_stack,
    std::span<const uint64_t, lora::kMaxActiveAdapters> lora_slab_dev_addrs,
    uint32_t token_pos,
    uint32_t kv_write_slot,
    uint64_t step_seq) noexcept {
  DeviceAdapterStateBlock blk{};
  blk.adapter_epoch = adapter_epoch;

  if (cvec_rt != nullptr) {
    blk.cvec = cvec_rt->device_state();
  }

  if (lora_stack != nullptr) {
    const uint32_t n = std::min(lora_stack->count, lora::kMaxActiveAdapters);
    blk.active_lora_count = n;
    for (uint32_t i = 0; i < n; ++i) {
      const auto& slot = lora_stack->slots[i];
      if (slot.adapter == nullptr || !slot.adapter->is_loaded()) continue;
      const float eff = slot.adapter->effective_scale(slot.scale);
      auto& dst = blk.lora_slots[i];
      dst.enabled = (eff != 0.0f && std::isfinite(eff)) ? 1u : 0u;
      dst.effective_scale = dst.enabled ? eff : 0.0f;
      dst.layer_start = 0u;
      dst.layer_end = kGlimmerLayers - 1u;
      dst.rank = slot.adapter->rank();
      dst.dtype = static_cast<uint8_t>(slot.adapter->plan().dtype);
      dst.slab_base_addr = lora_slab_dev_addrs[i];

      uint64_t lmask = 0ULL;
      uint8_t pmask = 0u;
      for (const auto& ld : slot.adapter->layers()) {
        if (ld.present_mask != 0u && ld.layer_idx < kGlimmerLayers) {
          lmask |= (1ULL << ld.layer_idx);
          pmask |= ld.present_mask;
        }
      }
      dst.layer_mask = lmask;
      dst.proj_mask = pmask;
    }
  }

  blk.step.token_pos = token_pos;
  blk.step.kv_write_slot = kv_write_slot;
  blk.step.step_sequence = step_seq;
  return blk;
}

// ---------------------------------------------------------------------------
// Glimmer HIP Graph Planner (Bucket Planner + R21 Super-node + Zero-Sync Ring)
// ---------------------------------------------------------------------------
struct GlimmerGraphStepInput {
  bool is_dflash2_verify = false;     // false => M=1 decode, true => M=16 DFlash-2 verify
  uint32_t kv_seq_len = 0u;
  uint64_t pointer_signature = 0ULL;  // KV cache + model weight + d_state base ptr hash
  uint64_t live_vram_used_bytes = 0ULL;
  strata::core::HipGraphBucketKvDtype kv_dtype = strata::core::HipGraphBucketKvDtype::Int8Q8;
  uint32_t residency_gen = 0u;
  uint64_t slab_binding_epoch = 0ULL; // bump ONLY on slab load/unload, NEVER on scale toggle
  strata::core::HipGraphBucketUnsafeOpFlags unsafe_flags =
      strata::core::HipGraphBucketUnsafeOpFlags::None;
  std::vector<uint32_t> cold_dma_layers{};
  bool enable_supernode_scheduler = false;
};

struct GlimmerGraphStepPlan {
  strata::core::HipGraphBucketDecision bucket_decision{};
  strata::core::r21::PartitionPlan supernode_plan{};
  bool requires_state_upload = false;
  bool requires_recapture = false;
  uint32_t spec_batch_size = 1u;
  uint32_t num_swa_layers = kGlimmerSwaLayers;
  uint32_t num_global_layers = kGlimmerGlobalLayers;
};

class GlimmerHipGraphPlanner {
 public:
  explicit GlimmerHipGraphPlanner(uint32_t zero_sync_ring_size = 16u,
                                  bool force_enable_bucket_for_tests = false)
      : bucket_planner_(make_glimmer_bucket_config(force_enable_bucket_for_tests)),
        supernode_scheduler_(make_glimmer_supernode_config()),
        zero_sync_cfg_(make_glimmer_zero_sync_config(zero_sync_ring_size)) {
    init_stop_tokens(zero_sync_ring_);
  }

  // Call ONLY when a LoRA GGUF slab or control vector backing buffer is bound/unbound.
  void on_slab_rebind(uint64_t new_slab_binding_epoch) noexcept {
    if (new_slab_binding_epoch != current_slab_epoch_) {
      current_slab_epoch_ = new_slab_binding_epoch;
      bucket_planner_.invalidate_on_lora_change(kIndirectAdapterTopologyHash ^ new_slab_binding_epoch);
      published_adapter_epoch_ = 0ULL;
    }
  }

  [[nodiscard]] GlimmerGraphStepPlan plan_step(
      const GlimmerGraphStepInput& in,
      uint64_t current_adapter_epoch) {
    GlimmerGraphStepPlan out{};
    out.spec_batch_size = in.is_dflash2_verify ? kDFlash2VerifyBatch : 1u;

    strata::core::HipGraphBucketRequest req{};
    req.arch_family = strata::core::HipGraphBucketArchFamily::Hybrid;
    req.batch_size = out.spec_batch_size;
    req.kv_seq_len = in.kv_seq_len;
    req.num_kernels = kGlimmerLayers *
                          (in.is_dflash2_verify ? kDFlash2OpsPerLayer : kDecodeOpsPerLayer) +
                      kHeadTailOps;
    req.topology_signature = in.is_dflash2_verify ? 0xDF1A540200000010ULL : 0x6111AA0100000001ULL;
    req.stream_mask = 1u;
    req.flags_tag = in.is_dflash2_verify ? 1u : 0u;
    req.residency_gen = in.residency_gen;
    req.spec_mode = in.is_dflash2_verify ? kSpecModeDFlash2VerifyM16 : kSpecModeDecodeM1;
    // Key by backing-slab binding epoch ONLY (never by live scale/enabled/layer_range).
    req.active_lora_hash = kIndirectAdapterTopologyHash ^ in.slab_binding_epoch;
    req.pointer_signature = in.pointer_signature;
    req.live_vram_used_bytes = in.live_vram_used_bytes;
    req.kv_dtype = in.kv_dtype;
    req.hc_q8_requested = false;
    req.ssd_spill_bytes = 0u;
    req.allow_ssd_spill = false;
    req.unsafe_op_flags = in.unsafe_flags;

    out.bucket_decision = bucket_planner_.plan_step(req);
    out.requires_recapture =
        (out.bucket_decision.action == strata::core::HipGraphBucketAction::CaptureAndCacheGraph);

    if (current_adapter_epoch != published_adapter_epoch_) {
      out.requires_state_upload = true;
      published_adapter_epoch_ = current_adapter_epoch;
    }

    if (in.enable_supernode_scheduler &&
        (out.bucket_decision.action == strata::core::HipGraphBucketAction::ReplayCachedGraph ||
         out.bucket_decision.action == strata::core::HipGraphBucketAction::CaptureAndCacheGraph)) {
      strata::core::r21::GraphCacheKey skey{};
      skey.width_t = out.spec_batch_size;
      skey.kv_bucket = out.bucket_decision.bucket.bucket_kv_len;
      skey.active_flags_mask = (in.is_dflash2_verify ? 1ULL : 0ULL);
      out.supernode_plan = supernode_scheduler_.schedule_round(skey, in.cold_dma_layers);
    }

    return out;
  }

  [[nodiscard]] const strata::core::ZeroSyncDecodeConfig& zero_sync_config() const noexcept {
    return zero_sync_cfg_;
  }
  [[nodiscard]] strata::core::DeviceDecodeRing& decode_ring() noexcept { return zero_sync_ring_; }
  [[nodiscard]] const strata::core::HipGraphBucketPlanner& bucket_planner() const noexcept {
    return bucket_planner_;
  }

 private:
  static strata::core::HipGraphBucketConfig make_glimmer_bucket_config(
      bool force_enable) {
    auto cfg = strata::core::hip_graph_bucket_make_preset_config(
        strata::core::HipGraphBucketBackend::HipRx7800XtGfx1101);
    cfg.custom_kv_buckets.assign(kGlimmerGlobalKvBuckets.begin(), kGlimmerGlobalKvBuckets.end());
    cfg.max_pad_ratio = 1.0;        // 13/52 Global layers only -> effective pad <= 0.25x
    cfg.max_cached_graphs = 64u;    // Holds full 5 widths x 7 buckets = 35 graphs without thrash
    (void)force_enable;
    return cfg;
  }

  static strata::core::r21::HipGraphSupernodeConfig make_glimmer_supernode_config() noexcept {
    strata::core::r21::HipGraphSupernodeConfig cfg{};
    cfg.enabled = true;
    cfg.num_layers = kGlimmerLayers;
    cfg.ops_per_layer = kDecodeOpsPerLayer;
    cfg.head_tail_ops = kHeadTailOps;
    cfg.ring_depth = 4u;
    cfg.max_cold_dma_splits = 8u;
    cfg.max_supported_width_t = kDFlash2VerifyBatch;
    cfg.max_kv_bucket = 262144u;    // Full 256K context support
    return cfg;
  }

  static strata::core::ZeroSyncDecodeConfig make_glimmer_zero_sync_config(
      uint32_t ring_size) noexcept {
    auto cfg = strata::core::ZeroSyncDecodeConfig::from_env();
    cfg.ring_size = (ring_size == 0u) ? 16u : std::min(ring_size, 64u);
    cfg.vocab_size = GlimmerConfig::kVocabSize;  // 202048
    return cfg;
  }

  static void init_stop_tokens(strata::core::DeviceDecodeRing& ring) noexcept {
    ring.add_stop_token(GlimmerConfig::kEosTokenId);  // 200001 (<|end_of_text|>)
    ring.add_stop_token(GlimmerConfig::kEotTokenId);  // 200008 (<|eot|>)
    // GlimmerConfig::kEomTokenId (200007) is intentionally NOT registered as STOP.
  }

  strata::core::HipGraphBucketPlanner bucket_planner_;
  strata::core::r21::HipGraphSupernodeScheduler supernode_scheduler_;
  strata::core::ZeroSyncDecodeConfig zero_sync_cfg_{};
  strata::core::DeviceDecodeRing zero_sync_ring_{};
  uint64_t current_slab_epoch_ = 0ULL;
  uint64_t published_adapter_epoch_ = 0ULL;
};

}  // namespace strata::glimmer::graph
