#pragma once

// ============================================================================
// Strata-RX7800XT — R24 GPU-MCU Lane 09 (Phase 3)
// Online In-WGP Hidden-State Monitoring & Real-Time Vector Steering
//
// Target Hardware:
//   AMD Radeon RX 7800 XT (gfx1101, RDNA3, 30 WGP / 60 CU, Wave32)
//   64 KiB CTA-LDS cap, Ubuntu 24.04.5 LTS, ROCm 10.2
//
// Operating Modes (strictly separated):
//   1. Track A — Passive Online Monitor (Delta-KLD = 0.0, read-only hidden[]):
//      Runs in the dedicated Control WGP (256 threads = 8 Wave32s) between
//      transformer layers on a read-only view of hidden[d_model]. Computes
//      exact dot-product and cosine similarity against up to 16 registered
//      probe vectors and emits a compact 32-byte MonitorEventRecord into a
//      lock-free GPU ring buffer ONLY when score >= threshold or a probe
//      state-machine transition occurs.
//   2. Track B — Online Vector Steering (opt-in, default-OFF):
//      When explicitly enabled and a probe trigger fires, applies bounded
//      in-place intervention h' = h + alpha * v (with optional max-delta norm
//      clamp ||delta||_2 <= max_delta_norm and optional L2 norm preservation)
//      directly in-WGP before the next layer executes, with zero CPU roundtrip.
//      When alpha == 0, steering_opt_in == false, or passive mode is active,
//      guarantees bit-exact 0-ULP invariance on hidden[].
//
// Hard Invariants:
//   - alignas(16) on all ABI / GPU-shared descriptors, records, and scratchpads
//   - ZERO environment-variable lookups or unsafe integer parsing
//   - DPP bound_ctrl strictly true (kDppBoundCtrl == true enforced)
//   - CTA-LDS scratch strictly <= 65536 bytes (64 KiB cap)
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_R24_HD __host__ __device__
#else
#define STRATA_R24_HD
#endif

namespace strata::r24::gpu_mcu {

// ----------------------------------------------------------------------------
// Hardware & Architectural Constants (RX 7800 XT / gfx1101 / RDNA3)
// ----------------------------------------------------------------------------
inline constexpr uint32_t kGfx1101WaveSize        = 32u;
inline constexpr uint32_t kControlWgpThreads      = 256u;
inline constexpr uint32_t kControlWgpWaves        = kControlWgpThreads / kGfx1101WaveSize; // 8 waves
inline constexpr uint32_t kMaxCtaLdsBytes         = 65536u; // 64 KiB CTA-LDS cap
inline constexpr uint32_t kMaxProbes              = 16u;
inline constexpr bool     kDppBoundCtrl           = true;   // Hard invariant: DPP bound_ctrl strictly true
inline constexpr float    kDefaultNormEpsilon     = 1.0e-12f;

static_assert(kControlWgpThreads == 256u, "Control WGP must be 256 threads");
static_assert(kControlWgpThreads % kGfx1101WaveSize == 0u, "Threads must be a multiple of Wave32");
static_assert(kDppBoundCtrl, "Hard invariant violated: DPP bound_ctrl must always be true");

// ----------------------------------------------------------------------------
// Enumerations & Event Flags
// ----------------------------------------------------------------------------
enum class MonitorOperatingMode : uint8_t {
  kDisabled       = 0u,
  kPassiveMonitor = 1u, // Track A: read-only, Delta-KLD = 0.0, 0-ULP invariance
  kOnlineSteering = 2u  // Track B: opt-in in-place vector steering (default-OFF)
};

enum class ProbeMetricKind : uint8_t {
  kCosineSimilarity = 0u,
  kDotProduct       = 1u
};

enum class ProbeTriggerDirection : uint8_t {
  kGreaterOrEqual = 0u, // trigger when score >= threshold
  kLessOrEqual    = 1u, // trigger when score <= threshold
  kAbsGreaterEq   = 2u  // trigger when |score| >= threshold
};

enum class ProbeState : uint8_t {
  kIdle      = 0u,
  kWarning   = 1u,
  kTriggered = 2u,
  kCooldown  = 3u
};

enum MonitorEventFlags : uint8_t {
  kFlagNone             = 0u,
  kFlagThresholdCrossed = 1u << 0u,
  kFlagStateTransition  = 1u << 1u,
  kFlagSteeringApplied  = 1u << 2u,
  kFlagNormClamped      = 1u << 3u,
  kFlagNormPreserved    = 1u << 4u,
  kFlagNonFiniteGuarded = 1u << 5u
};

// ----------------------------------------------------------------------------
// Compact 32-Byte GPU Ring Event Record (alignas(16))
// ----------------------------------------------------------------------------
struct alignas(16) MonitorEventRecord {
  uint32_t token_pos;       //  0..3  : Decode/prefill token position
  uint16_t layer_idx;       //  4..5  : Transformer layer index (0..N-1)
  uint8_t  probe_id;        //  6     : Registered probe slot [0..15]
  uint8_t  flags;           //  7     : Bitmask of MonitorEventFlags
  uint8_t  prev_state;      //  8     : ProbeState before evaluation
  uint8_t  next_state;      //  9     : ProbeState after evaluation
  uint8_t  metric_kind;     // 10     : ProbeMetricKind
  uint8_t  mode;            // 11     : MonitorOperatingMode
  float    score;           // 12..15 : Selected metric value (cosine or dot)
  float    dot_product;     // 16..19 : Exact dot(hidden, probe)
  float    hidden_l2_norm;  // 20..23 : ||hidden||_2 prior to steering
  float    applied_alpha;   // 24..27 : 0.0f in Track A; effective alpha in Track B
  uint32_t seq_no;          // 28..31 : Monotonic ring sequence number
};

static_assert(sizeof(MonitorEventRecord) == 32u,
              "MonitorEventRecord must be exactly 32 bytes");
static_assert(alignof(MonitorEventRecord) == 16u,
              "MonitorEventRecord must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<MonitorEventRecord>,
              "MonitorEventRecord must be trivially copyable for GPU ring DMA");

// ----------------------------------------------------------------------------
// Probe Descriptor & Per-Probe Steering Policy (alignas(16))
// ----------------------------------------------------------------------------
struct alignas(16) ProbeDescriptor {
  const float*          vector_ptr;          // Device/host pointer to probe vector [d_model]
  float                 precomputed_l2_norm; // Optional precomputed ||v||_2 (<=0 computes on-the-fly)
  float                 threshold;           // Primary trigger threshold
  float                 warning_threshold;   // Hysteresis warning threshold
  float                 release_threshold;   // Hysteresis release threshold
  float                 steering_alpha;      // Track B scale factor (0.0f => no-op)
  float                 max_delta_norm;      // Clamp ||delta||_2 <= max_delta_norm (<=0 disables clamp)
  uint16_t              min_layer;           // Inclusive start layer
  uint16_t              max_layer;           // Inclusive end layer
  uint16_t              cooldown_steps;      // Steps in kCooldown after release
  uint8_t               probe_id;            // Slot [0..15]
  ProbeMetricKind       metric_kind;         // Cosine or dot product
  ProbeTriggerDirection trigger_dir;         // >=, <=, or |score| >=
  uint8_t               enabled;             // 0 = inactive, 1 = active
  uint8_t               steer_on_trigger;    // 0 = monitor-only probe, 1 = eligible for Track B steering
  uint8_t               preserve_l2_norm;    // 0 = additive h + delta, 1 = rescale ||h'||_2 == ||h||_2
};

static_assert(alignof(ProbeDescriptor) >= 16u,
              "ProbeDescriptor must be at least 16-byte aligned");

struct alignas(16) ProbeRuntimeState {
  ProbeState state;
  uint8_t    reserved0;
  uint16_t   cooldown_remaining;
  uint32_t   trigger_count;
  uint32_t   transition_count;
  float      last_score;
};

static_assert(alignof(ProbeRuntimeState) == 16u,
              "ProbeRuntimeState must be 16-byte aligned");

// ----------------------------------------------------------------------------
// Operating Configuration (Track B is STRICTLY default-OFF)
// ----------------------------------------------------------------------------
struct alignas(16) OnlineMonitorConfig {
  MonitorOperatingMode mode;                // Default: kPassiveMonitor (Track A)
  uint8_t              steering_opt_in;     // Default: 0 (Track B opt-in MUST be explicitly set)
  uint8_t              emit_on_transition;  // Default: 1 (emit ring event on state transition)
  uint8_t              preserve_l2_norm_global; // Global override if 1
  float                global_max_delta_norm;   // Global cap on total ||delta||_2 (<=0 disables)
  float                norm_epsilon;            // Guard epsilon for division by norm
  uint32_t             d_model;                 // Hidden dimension (e.g., 4096, 5120)
  uint32_t             num_probes;              // Active probe count [0..16]

  STRATA_R24_HD static constexpr OnlineMonitorConfig make_passive_default(
      uint32_t hidden_dim, uint32_t active_probes) noexcept {
    OnlineMonitorConfig cfg{};
    cfg.mode                    = MonitorOperatingMode::kPassiveMonitor;
    cfg.steering_opt_in         = 0u; // Track B default-OFF
    cfg.emit_on_transition      = 1u;
    cfg.preserve_l2_norm_global = 0u;
    cfg.global_max_delta_norm   = 0.0f;
    cfg.norm_epsilon            = kDefaultNormEpsilon;
    cfg.d_model                 = hidden_dim;
    cfg.num_probes              = active_probes <= kMaxProbes ? active_probes : kMaxProbes;
    return cfg;
  }

  STRATA_R24_HD static constexpr OnlineMonitorConfig make_steering_opt_in(
      uint32_t hidden_dim,
      uint32_t active_probes,
      float    max_delta_norm = 0.0f,
      bool     preserve_norm  = false) noexcept {
    OnlineMonitorConfig cfg     = make_passive_default(hidden_dim, active_probes);
    cfg.mode                    = MonitorOperatingMode::kOnlineSteering;
    cfg.steering_opt_in         = 1u;
    cfg.global_max_delta_norm   = max_delta_norm;
    cfg.preserve_l2_norm_global = preserve_norm ? 1u : 0u;
    return cfg;
  }
};

static_assert(alignof(OnlineMonitorConfig) == 16u,
              "OnlineMonitorConfig must be 16-byte aligned");

// ----------------------------------------------------------------------------
// Control WGP 256-Thread / 8-Wave32 LDS Reduction Scratchpad (<= 64 KiB)
// ----------------------------------------------------------------------------
struct alignas(16) WgpReductionScratch {
  // 8 Wave32 partial sums per metric: hidden_norm2 + 16 probe dots + 16 probe norm2
  // Stored in double for exactness across high d_model; total footprint is tiny (~2.1 KiB).
  double hidden_norm2_waves[kControlWgpWaves];
  double probe_dot_waves[kMaxProbes][kControlWgpWaves];
  double probe_norm2_waves[kMaxProbes][kControlWgpWaves];
  double delta_norm2_waves[kControlWgpWaves];
  double post_norm2_waves[kControlWgpWaves];
};

static_assert(alignof(WgpReductionScratch) == 16u,
              "WgpReductionScratch must be 16-byte aligned");
static_assert(sizeof(WgpReductionScratch) <= kMaxCtaLdsBytes,
              "WgpReductionScratch exceeds gfx1101 64 KiB CTA-LDS cap");

// ----------------------------------------------------------------------------
// Lock-Free GPU-MCU Sparse Event Ring Buffer
// Power-of-2 capacity, non-blocking producer (never stalls inference),
// atomic write/read indices, wraparound & overwrite accounting.
// ----------------------------------------------------------------------------
template <uint32_t Capacity>
class alignas(16) MonitorRingBuffer {
  static_assert(Capacity >= 2u && ((Capacity & (Capacity - 1u)) == 0u),
                "MonitorRingBuffer Capacity must be a power of 2 >= 2");

 public:
  static constexpr uint32_t kCapacity = Capacity;
  static constexpr uint32_t kMask     = Capacity - 1u;

  MonitorRingBuffer() noexcept { reset(); }

  void reset() noexcept {
    write_idx_.store(0u, std::memory_order_relaxed);
    read_idx_.store(0u, std::memory_order_relaxed);
    overwritten_count_.store(0u, std::memory_order_relaxed);
    total_pushed_.store(0u, std::memory_order_relaxed);
  }

  // Non-blocking lock-free push. If full, advances read_idx_ (overwrite-oldest)
  // so Control WGP never stalls decode latency.
  uint32_t push_overwrite(MonitorEventRecord rec) noexcept {
    const uint64_t w = write_idx_.fetch_add(1u, std::memory_order_acq_rel);
    const uint32_t seq = static_cast<uint32_t>(w + 1u);
    rec.seq_no = seq;
    slots_[w & kMask] = rec;

    // If producer lapped consumer, advance read_idx_ to keep unread window <= Capacity
    uint64_t r = read_idx_.load(std::memory_order_acquire);
    while ((w + 1u) > r + Capacity) {
      const uint64_t target_r = (w + 1u) - Capacity;
      if (read_idx_.compare_exchange_weak(
              r, target_r, std::memory_order_acq_rel, std::memory_order_acquire)) {
        overwritten_count_.fetch_add(target_r - r, std::memory_order_relaxed);
        break;
      }
    }
    total_pushed_.fetch_add(1u, std::memory_order_release);
    return seq;
  }

  // Consumer pop of oldest unread record.
  bool pop(MonitorEventRecord& out) noexcept {
    uint64_t r = read_idx_.load(std::memory_order_acquire);
    const uint64_t w = write_idx_.load(std::memory_order_acquire);
    if (r >= w) {
      return false;
    }
    out = slots_[r & kMask];
    read_idx_.store(r + 1u, std::memory_order_release);
    return true;
  }

  uint64_t size() const noexcept {
    const uint64_t w = write_idx_.load(std::memory_order_acquire);
    const uint64_t r = read_idx_.load(std::memory_order_acquire);
    return (w >= r) ? (w - r) : 0u;
  }

  uint64_t total_pushed() const noexcept {
    return total_pushed_.load(std::memory_order_acquire);
  }

  uint64_t overwritten_count() const noexcept {
    return overwritten_count_.load(std::memory_order_acquire);
  }

  uint64_t wrap_count() const noexcept {
    return total_pushed() / Capacity;
  }

  bool empty() const noexcept { return size() == 0u; }

 private:
  alignas(16) std::atomic<uint64_t> write_idx_{0u};
  alignas(16) std::atomic<uint64_t> read_idx_{0u};
  alignas(16) std::atomic<uint64_t> overwritten_count_{0u};
  alignas(16) std::atomic<uint64_t> total_pushed_{0u};
  alignas(16) std::array<MonitorEventRecord, Capacity> slots_{};
};

// ----------------------------------------------------------------------------
// Evaluation & Step Output Structures (alignas(16))
// ----------------------------------------------------------------------------
struct alignas(16) ProbeEvaluationResult {
  double     dot_product;
  double     cosine_similarity;
  double     probe_l2_norm;
  double     score;
  ProbeState prev_state;
  ProbeState next_state;
  uint8_t    probe_id;
  uint8_t    threshold_crossed;
  uint8_t    state_transitioned;
  uint8_t    event_emitted;
  uint8_t    non_finite_detected;
  uint8_t    reserved[3];
};

static_assert(alignof(ProbeEvaluationResult) == 16u,
              "ProbeEvaluationResult must be 16-byte aligned");

struct alignas(16) MonitorStepSummary {
  double   hidden_l2_norm_before;
  double   hidden_l2_norm_after;
  double   applied_delta_l2_norm;
  uint32_t events_emitted;
  uint32_t probes_evaluated;
  uint32_t probes_triggered;
  uint8_t  steering_applied;
  uint8_t  norm_clamped;
  uint8_t  norm_preserved;
  uint8_t  non_finite_guarded;
};

static_assert(alignof(MonitorStepSummary) == 16u,
              "MonitorStepSummary must be 16-byte aligned");

// ----------------------------------------------------------------------------
// Bandwidth Comparison Report (Full Offline Dump vs Sparse GPU-MCU Ring)
// ----------------------------------------------------------------------------
struct alignas(16) BandwidthComparisonReport {
  uint64_t full_dump_bytes;        // num_layers * d_model * elem_bytes * num_tokens
  uint64_t sparse_ring_bytes;      // emitted_events * sizeof(MonitorEventRecord)
  uint64_t bytes_saved;            // full_dump_bytes - sparse_ring_bytes
  double   reduction_percent;      // (1 - sparse / full) * 100.0
  double   reduction_factor;       // full / sparse (or +inf if sparse == 0)
  double   full_dump_mb_per_sec;   // At given tokens_per_sec
  double   sparse_ring_mb_per_sec; // At given tokens_per_sec
};

static_assert(alignof(BandwidthComparisonReport) == 16u,
              "BandwidthComparisonReport must be 16-byte aligned");

STRATA_R24_HD inline BandwidthComparisonReport compute_bandwidth_comparison(
    uint32_t num_layers,
    uint32_t d_model,
    uint32_t elem_bytes, // e.g., 2 for FP16/BF16, 4 for FP32
    uint64_t num_tokens,
    uint64_t emitted_events,
    double   tokens_per_sec = 60.0) noexcept {
  BandwidthComparisonReport rep{};
  rep.full_dump_bytes =
      static_cast<uint64_t>(num_layers) *
      static_cast<uint64_t>(d_model) *
      static_cast<uint64_t>(elem_bytes) *
      num_tokens;
  rep.sparse_ring_bytes =
      emitted_events * static_cast<uint64_t>(sizeof(MonitorEventRecord));
  rep.bytes_saved = (rep.full_dump_bytes >= rep.sparse_ring_bytes)
                        ? (rep.full_dump_bytes - rep.sparse_ring_bytes)
                        : 0u;

  if (rep.full_dump_bytes > 0u) {
    const double ratio =
        static_cast<double>(rep.sparse_ring_bytes) /
        static_cast<double>(rep.full_dump_bytes);
    rep.reduction_percent = (1.0 - ratio) * 100.0;
    rep.reduction_factor  = (rep.sparse_ring_bytes > 0u)
                                ? (static_cast<double>(rep.full_dump_bytes) /
                                   static_cast<double>(rep.sparse_ring_bytes))
                                : std::numeric_limits<double>::infinity();
  } else {
    rep.reduction_percent = 0.0;
    rep.reduction_factor  = 1.0;
  }

  constexpr double kBytesPerMB = 1024.0 * 1024.0;
  if (num_tokens > 0u && tokens_per_sec > 0.0) {
    const double duration_sec = static_cast<double>(num_tokens) / tokens_per_sec;
    rep.full_dump_mb_per_sec   = (static_cast<double>(rep.full_dump_bytes) / kBytesPerMB) / duration_sec;
    rep.sparse_ring_mb_per_sec = (static_cast<double>(rep.sparse_ring_bytes) / kBytesPerMB) / duration_sec;
  } else {
    rep.full_dump_mb_per_sec   = 0.0;
    rep.sparse_ring_mb_per_sec = 0.0;
  }
  return rep;
}

// ----------------------------------------------------------------------------
// Internal Helpers: Finite Checks, Trigger Predicate, State Machine
// ----------------------------------------------------------------------------
namespace detail {

STRATA_R24_HD inline bool is_finite_f32(float x) noexcept {
  return std::isfinite(x);
}

STRATA_R24_HD inline bool is_finite_f64(double x) noexcept {
  return std::isfinite(x);
}

STRATA_R24_HD inline bool check_threshold(
    double score, float threshold, ProbeTriggerDirection dir) noexcept {
  const double thr = static_cast<double>(threshold);
  switch (dir) {
    case ProbeTriggerDirection::kGreaterOrEqual:
      return score >= thr;
    case ProbeTriggerDirection::kLessOrEqual:
      return score <= thr;
    case ProbeTriggerDirection::kAbsGreaterEq:
      return std::fabs(score) >= std::fabs(thr);
  }
  return false;
}

STRATA_R24_HD inline ProbeState advance_probe_state(
    ProbeRuntimeState& st,
    const ProbeDescriptor& desc,
    double score,
    bool triggered) noexcept {
  const ProbeState prev = st.state;
  ProbeState next = prev;

  const bool warn_crossed =
      check_threshold(score, desc.warning_threshold, desc.trigger_dir);
  const bool still_above_release =
      check_threshold(score, desc.release_threshold, desc.trigger_dir);

  if (triggered) {
    next = ProbeState::kTriggered;
    st.cooldown_remaining = desc.cooldown_steps;
    st.trigger_count += 1u;
  } else {
    switch (prev) {
      case ProbeState::kIdle:
        next = warn_crossed ? ProbeState::kWarning : ProbeState::kIdle;
        break;
      case ProbeState::kWarning:
        if (!still_above_release) {
          next = ProbeState::kIdle;
        }
        break;
      case ProbeState::kTriggered:
        if (!still_above_release) {
          if (desc.cooldown_steps > 0u) {
            next = ProbeState::kCooldown;
            st.cooldown_remaining = desc.cooldown_steps;
          } else {
            next = ProbeState::kIdle;
          }
        }
        break;
      case ProbeState::kCooldown:
        if (st.cooldown_remaining > 1u) {
          st.cooldown_remaining -= 1u;
          next = ProbeState::kCooldown;
        } else {
          st.cooldown_remaining = 0u;
          next = warn_crossed ? ProbeState::kWarning : ProbeState::kIdle;
        }
        break;
    }
  }

  if (next != prev) {
    st.transition_count += 1u;
  }
  st.state      = next;
  st.last_score = static_cast<float>(score);
  return next;
}

// Simulates the exact 256-thread (8 Wave32) Control WGP reduction topology
// using double accumulators and deterministic Wave32 -> LDS -> Wave0 fold.
inline bool wgp_reduce_hidden_and_probes(
    const float* hidden,
    uint32_t d_model,
    const ProbeDescriptor* probes,
    uint32_t num_probes,
    uint16_t layer_idx,
    WgpReductionScratch& scratch,
    double& out_hidden_norm2,
    std::array<double, kMaxProbes>& out_dots,
    std::array<double, kMaxProbes>& out_probe_norm2,
    std::array<uint8_t, kMaxProbes>& out_probe_non_finite) noexcept {
  bool hidden_non_finite = false;

  for (uint32_t w = 0u; w < kControlWgpWaves; ++w) {
    scratch.hidden_norm2_waves[w] = 0.0;
    for (uint32_t p = 0u; p < num_probes; ++p) {
      scratch.probe_dot_waves[p][w]   = 0.0;
      scratch.probe_norm2_waves[p][w] = 0.0;
    }
  }
  out_probe_non_finite.fill(0u);

  // 8 Wave32s x 32 lanes = 256 Control WGP threads
  for (uint32_t wave = 0u; wave < kControlWgpWaves; ++wave) {
    double wave_h2 = 0.0;
    double wave_dot[kMaxProbes]   = {};
    double wave_p2[kMaxProbes]    = {};

    for (uint32_t lane = 0u; lane < kGfx1101WaveSize; ++lane) {
      const uint32_t tid = wave * kGfx1101WaveSize + lane;
      double lane_h2 = 0.0;
      double lane_dot[kMaxProbes] = {};
      double lane_p2[kMaxProbes]  = {};

      for (uint32_t i = tid; i < d_model; i += kControlWgpThreads) {
        const float hv = hidden[i];
        if (!is_finite_f32(hv)) {
          hidden_non_finite = true;
          continue;
        }
        const double hd = static_cast<double>(hv);
        lane_h2 += hd * hd;

        for (uint32_t p = 0u; p < num_probes; ++p) {
          const ProbeDescriptor& desc = probes[p];
          if (!desc.enabled || desc.vector_ptr == nullptr ||
              layer_idx < desc.min_layer || layer_idx > desc.max_layer) {
            continue;
          }
          const float pv = desc.vector_ptr[i];
          if (!is_finite_f32(pv)) {
            out_probe_non_finite[p] = 1u;
            continue;
          }
          const double pd = static_cast<double>(pv);
          lane_dot[p] += hd * pd;
          if (desc.precomputed_l2_norm <= 0.0f) {
            lane_p2[p] += pd * pd;
          }
        }
      }

      // Wave32 reduction (on gfx1101: DPP with bound_ctrl=true + ds_swizzle)
      wave_h2 += lane_h2;
      for (uint32_t p = 0u; p < num_probes; ++p) {
        wave_dot[p] += lane_dot[p];
        wave_p2[p]  += lane_p2[p];
      }
    }

    scratch.hidden_norm2_waves[wave] = wave_h2;
    for (uint32_t p = 0u; p < num_probes; ++p) {
      scratch.probe_dot_waves[p][wave]   = wave_dot[p];
      scratch.probe_norm2_waves[p][wave] = wave_p2[p];
    }
  }

  // Final 8-wave fold in LDS (Wave 0)
  out_hidden_norm2 = 0.0;
  for (uint32_t p = 0u; p < num_probes; ++p) {
    out_dots[p]        = 0.0;
    out_probe_norm2[p] = 0.0;
  }
  for (uint32_t wave = 0u; wave < kControlWgpWaves; ++wave) {
    out_hidden_norm2 += scratch.hidden_norm2_waves[wave];
    for (uint32_t p = 0u; p < num_probes; ++p) {
      out_dots[p]        += scratch.probe_dot_waves[p][wave];
      out_probe_norm2[p] += scratch.probe_norm2_waves[p][wave];
    }
  }
  return !hidden_non_finite;
}

} // namespace detail

// ----------------------------------------------------------------------------
// Main Phase 3 Engine: OnlineHiddenMonitorSteeringEngine
// ----------------------------------------------------------------------------
template <uint32_t RingCapacity = 1024u>
class alignas(16) OnlineHiddenMonitorSteeringEngine {
 public:
  explicit OnlineHiddenMonitorSteeringEngine(
      const OnlineMonitorConfig& cfg) noexcept
      : config_(cfg) {
    if (config_.num_probes > kMaxProbes) {
      config_.num_probes = kMaxProbes;
    }
    reset_states();
  }

  void reset_states() noexcept {
    for (uint32_t p = 0u; p < kMaxProbes; ++p) {
      states_[p] = ProbeRuntimeState{
          ProbeState::kIdle, 0u, 0u, 0u, 0u, 0.0f};
    }
    ring_.reset();
  }

  void set_config(const OnlineMonitorConfig& cfg) noexcept {
    config_ = cfg;
    if (config_.num_probes > kMaxProbes) {
      config_.num_probes = kMaxProbes;
    }
  }

  const OnlineMonitorConfig& config() const noexcept { return config_; }

  bool register_probe(const ProbeDescriptor& desc) noexcept {
    if (desc.probe_id >= kMaxProbes) {
      return false;
    }
    probes_[desc.probe_id] = desc;
    if (desc.probe_id + 1u > config_.num_probes) {
      config_.num_probes = desc.probe_id + 1u;
    }
    return true;
  }

  const ProbeRuntimeState& probe_state(uint8_t probe_id) const noexcept {
    return states_[probe_id < kMaxProbes ? probe_id : 0u];
  }

  MonitorRingBuffer<RingCapacity>& ring() noexcept { return ring_; }
  const MonitorRingBuffer<RingCapacity>& ring() const noexcept { return ring_; }

  // ==========================================================================
  // TRACK A: Passive Online Monitor (Read-Only hidden[], Delta-KLD = 0.0)
  // Physically accepts `const float* hidden` — impossible to mutate hidden[].
  // ==========================================================================
  MonitorStepSummary evaluate_passive(
      const float* hidden,
      uint32_t token_pos,
      uint16_t layer_idx,
      std::array<ProbeEvaluationResult, kMaxProbes>* out_results = nullptr) noexcept {
    MonitorStepSummary summary{};
    if (config_.mode == MonitorOperatingMode::kDisabled ||
        hidden == nullptr || config_.d_model == 0u) {
      return summary;
    }

    const uint32_t n_probes = std::min(config_.num_probes, kMaxProbes);
    double hidden_norm2 = 0.0;
    std::array<double, kMaxProbes> dots{};
    std::array<double, kMaxProbes> probe_norm2{};
    std::array<uint8_t, kMaxProbes> probe_non_finite{};

    const bool hidden_finite = detail::wgp_reduce_hidden_and_probes(
        hidden, config_.d_model, probes_.data(), n_probes, layer_idx,
        scratch_, hidden_norm2, dots, probe_norm2, probe_non_finite);

    const double hidden_norm =
        hidden_finite ? std::sqrt(hidden_norm2) : std::numeric_limits<double>::quiet_NaN();
    summary.hidden_l2_norm_before = hidden_norm;
    summary.hidden_l2_norm_after  = hidden_norm;
    summary.applied_delta_l2_norm = 0.0;
    summary.non_finite_guarded    = hidden_finite ? 0u : 1u;

    const double eps = static_cast<double>(
        config_.norm_epsilon > 0.0f ? config_.norm_epsilon : kDefaultNormEpsilon);

    for (uint32_t p = 0u; p < n_probes; ++p) {
      const ProbeDescriptor& desc = probes_[p];
      ProbeEvaluationResult eval{};
      eval.probe_id = desc.probe_id;
      eval.prev_state = states_[p].state;
      eval.next_state = states_[p].state;

      if (!desc.enabled || desc.vector_ptr == nullptr ||
          layer_idx < desc.min_layer || layer_idx > desc.max_layer) {
        if (out_results != nullptr) {
          (*out_results)[p] = eval;
        }
        continue;
      }

      summary.probes_evaluated += 1u;

      if (!hidden_finite || probe_non_finite[p] != 0u ||
          !detail::is_finite_f32(desc.precomputed_l2_norm)) {
        eval.non_finite_detected = 1u;
        summary.non_finite_guarded = 1u;
        if (out_results != nullptr) {
          (*out_results)[p] = eval;
        }
        continue;
      }

      const double p_norm = (desc.precomputed_l2_norm > 0.0f)
                                ? static_cast<double>(desc.precomputed_l2_norm)
                                : std::sqrt(probe_norm2[p]);
      const double denom = hidden_norm * p_norm;
      const double cos_sim = (denom > eps) ? (dots[p] / denom) : 0.0;
      const double score =
          (desc.metric_kind == ProbeMetricKind::kCosineSimilarity) ? cos_sim : dots[p];

      const bool triggered =
          detail::check_threshold(score, desc.threshold, desc.trigger_dir);
      const ProbeState prev_st = states_[p].state;
      const ProbeState next_st =
          detail::advance_probe_state(states_[p], desc, score, triggered);
      const bool transitioned = (next_st != prev_st);

      eval.dot_product        = dots[p];
      eval.cosine_similarity  = cos_sim;
      eval.probe_l2_norm      = p_norm;
      eval.score              = score;
      eval.prev_state         = prev_st;
      eval.next_state         = next_st;
      eval.threshold_crossed  = triggered ? 1u : 0u;
      eval.state_transitioned = transitioned ? 1u : 0u;

      if (triggered) {
        summary.probes_triggered += 1u;
      }

      const bool should_emit =
          triggered || (config_.emit_on_transition != 0u && transitioned);
      if (should_emit) {
        uint8_t flags = kFlagNone;
        if (triggered) {
          flags |= kFlagThresholdCrossed;
        }
        if (transitioned) {
          flags |= kFlagStateTransition;
        }
        MonitorEventRecord rec{};
        rec.token_pos      = token_pos;
        rec.layer_idx      = layer_idx;
        rec.probe_id       = desc.probe_id;
        rec.flags          = flags;
        rec.prev_state     = static_cast<uint8_t>(prev_st);
        rec.next_state     = static_cast<uint8_t>(next_st);
        rec.metric_kind    = static_cast<uint8_t>(desc.metric_kind);
        rec.mode           = static_cast<uint8_t>(MonitorOperatingMode::kPassiveMonitor);
        rec.score          = static_cast<float>(score);
        rec.dot_product    = static_cast<float>(dots[p]);
        rec.hidden_l2_norm = static_cast<float>(hidden_norm);
        rec.applied_alpha  = 0.0f; // Track A invariant
        ring_.push_overwrite(rec);

        eval.event_emitted = 1u;
        summary.events_emitted += 1u;
      }

      if (out_results != nullptr) {
        (*out_results)[p] = eval;
      }
    }

    return summary;
  }

  // ==========================================================================
  // TRACK B: Online Vector Steering (Opt-In, Default-OFF)
  // If mode != kOnlineSteering OR steering_opt_in == 0, delegates strictly to
  // Track A read-only passive monitor (0-ULP invariance).
  // When active and triggered, computes bounded in-place h' = h + alpha * v
  // with non-finite guard, max-delta clamp, and optional L2 norm preservation.
  // ==========================================================================
  MonitorStepSummary evaluate_and_steer(
      float* hidden,
      uint32_t token_pos,
      uint16_t layer_idx,
      std::array<ProbeEvaluationResult, kMaxProbes>* out_results = nullptr) noexcept {
    // Hard gate: if not explicitly opted into Track B, delegate to read-only Track A
    if (config_.mode != MonitorOperatingMode::kOnlineSteering ||
        config_.steering_opt_in == 0u) {
      return evaluate_passive(
          static_cast<const float*>(hidden), token_pos, layer_idx, out_results);
    }

    MonitorStepSummary summary{};
    if (hidden == nullptr || config_.d_model == 0u) {
      return summary;
    }

    const uint32_t n_probes = std::min(config_.num_probes, kMaxProbes);
    double hidden_norm2 = 0.0;
    std::array<double, kMaxProbes> dots{};
    std::array<double, kMaxProbes> probe_norm2{};
    std::array<uint8_t, kMaxProbes> probe_non_finite{};

    const bool hidden_finite = detail::wgp_reduce_hidden_and_probes(
        static_cast<const float*>(hidden), config_.d_model, probes_.data(),
        n_probes, layer_idx, scratch_, hidden_norm2, dots, probe_norm2,
        probe_non_finite);

    const double eps = static_cast<double>(
        config_.norm_epsilon > 0.0f ? config_.norm_epsilon : kDefaultNormEpsilon);

    if (!hidden_finite || !detail::is_finite_f64(hidden_norm2)) {
      summary.hidden_l2_norm_before = std::numeric_limits<double>::quiet_NaN();
      summary.hidden_l2_norm_after  = std::numeric_limits<double>::quiet_NaN();
      summary.non_finite_guarded    = 1u;
      // Emit guard record without touching hidden[] (0-ULP preservation on corrupt input)
      MonitorEventRecord rec{};
      rec.token_pos      = token_pos;
      rec.layer_idx      = layer_idx;
      rec.probe_id       = 0xFFu;
      rec.flags          = kFlagNonFiniteGuarded;
      rec.mode           = static_cast<uint8_t>(MonitorOperatingMode::kOnlineSteering);
      rec.applied_alpha  = 0.0f;
      ring_.push_overwrite(rec);
      summary.events_emitted = 1u;
      return summary;
    }

    const double hidden_norm_before = std::sqrt(hidden_norm2);
    summary.hidden_l2_norm_before = hidden_norm_before;
    summary.hidden_l2_norm_after  = hidden_norm_before;

    // Phase 1: Evaluate all probes and collect active steering terms
    std::array<double, kMaxProbes> effective_alphas{};
    std::array<ProbeEvaluationResult, kMaxProbes> local_evals{};
    bool any_steering_requested = false;
    bool preserve_norm          = (config_.preserve_l2_norm_global != 0u);
    double effective_max_delta  = (config_.global_max_delta_norm > 0.0f)
                                      ? static_cast<double>(config_.global_max_delta_norm)
                                      : 0.0;
    bool steering_non_finite_abort = false;

    for (uint32_t p = 0u; p < n_probes; ++p) {
      const ProbeDescriptor& desc = probes_[p];
      ProbeEvaluationResult& eval = local_evals[p];
      eval.probe_id   = desc.probe_id;
      eval.prev_state = states_[p].state;
      eval.next_state = states_[p].state;

      if (!desc.enabled || desc.vector_ptr == nullptr ||
          layer_idx < desc.min_layer || layer_idx > desc.max_layer) {
        continue;
      }

      summary.probes_evaluated += 1u;

      if (probe_non_finite[p] != 0u ||
          !detail::is_finite_f32(desc.precomputed_l2_norm) ||
          !detail::is_finite_f32(desc.steering_alpha) ||
          !detail::is_finite_f32(desc.max_delta_norm)) {
        eval.non_finite_detected = 1u;
        summary.non_finite_guarded = 1u;
        steering_non_finite_abort = true;
        continue;
      }

      const double p_norm = (desc.precomputed_l2_norm > 0.0f)
                                ? static_cast<double>(desc.precomputed_l2_norm)
                                : std::sqrt(probe_norm2[p]);
      const double denom   = hidden_norm_before * p_norm;
      const double cos_sim = (denom > eps) ? (dots[p] / denom) : 0.0;
      const double score =
          (desc.metric_kind == ProbeMetricKind::kCosineSimilarity) ? cos_sim : dots[p];

      const bool triggered =
          detail::check_threshold(score, desc.threshold, desc.trigger_dir);
      const ProbeState prev_st = states_[p].state;
      const ProbeState next_st =
          detail::advance_probe_state(states_[p], desc, score, triggered);
      const bool transitioned = (next_st != prev_st);

      eval.dot_product        = dots[p];
      eval.cosine_similarity  = cos_sim;
      eval.probe_l2_norm      = p_norm;
      eval.score              = score;
      eval.prev_state         = prev_st;
      eval.next_state         = next_st;
      eval.threshold_crossed  = triggered ? 1u : 0u;
      eval.state_transitioned = transitioned ? 1u : 0u;

      if (triggered) {
        summary.probes_triggered += 1u;
        if (desc.steer_on_trigger != 0u && desc.steering_alpha != 0.0f) {
          effective_alphas[p] = static_cast<double>(desc.steering_alpha);
          any_steering_requested = true;
          if (desc.preserve_l2_norm != 0u) {
            preserve_norm = true;
          }
          if (desc.max_delta_norm > 0.0f) {
            const double p_cap = static_cast<double>(desc.max_delta_norm);
            if (effective_max_delta <= 0.0 || p_cap < effective_max_delta) {
              effective_max_delta = p_cap;
            }
          }
        }
      }
    }

    // Phase 2: Compute total delta norm in Control WGP (read-only dry pass)
    // Guarantees zero partial writes if non-finite or zero-delta occurs.
    double delta_scale = 1.0;
    double raw_delta_norm = 0.0;
    bool will_steer = any_steering_requested && !steering_non_finite_abort;

    if (will_steer) {
      double delta_norm2 = 0.0;
      for (uint32_t wave = 0u; wave < kControlWgpWaves; ++wave) {
        double wave_d2 = 0.0;
        for (uint32_t lane = 0u; lane < kGfx1101WaveSize; ++lane) {
          const uint32_t tid = wave * kGfx1101WaveSize + lane;
          double lane_d2 = 0.0;
          for (uint32_t i = tid; i < config_.d_model; i += kControlWgpThreads) {
            double d = 0.0;
            for (uint32_t p = 0u; p < n_probes; ++p) {
              if (effective_alphas[p] != 0.0) {
                d += effective_alphas[p] * static_cast<double>(probes_[p].vector_ptr[i]);
              }
            }
            if (!detail::is_finite_f64(d)) {
              steering_non_finite_abort = true;
            } else {
              lane_d2 += d * d;
            }
          }
          wave_d2 += lane_d2;
        }
        scratch_.delta_norm2_waves[wave] = wave_d2;
        delta_norm2 += wave_d2;
      }

      if (steering_non_finite_abort || !detail::is_finite_f64(delta_norm2)) {
        will_steer = false;
        summary.non_finite_guarded = 1u;
      } else {
        raw_delta_norm = std::sqrt(delta_norm2);
        if (raw_delta_norm <= 0.0) {
          // Exact 0-delta -> do not touch hidden[] (0-ULP invariance)
          will_steer = false;
        } else if (effective_max_delta > 0.0 && raw_delta_norm > effective_max_delta) {
          delta_scale = effective_max_delta / raw_delta_norm;
          summary.norm_clamped = 1u;
        }
      }
    }

    // Phase 3: Apply bounded in-place steering directly in Control WGP
    if (will_steer) {
      double post_norm2 = 0.0;
      for (uint32_t wave = 0u; wave < kControlWgpWaves; ++wave) {
        double wave_p2 = 0.0;
        for (uint32_t lane = 0u; lane < kGfx1101WaveSize; ++lane) {
          const uint32_t tid = wave * kGfx1101WaveSize + lane;
          double lane_p2 = 0.0;
          for (uint32_t i = tid; i < config_.d_model; i += kControlWgpThreads) {
            double d = 0.0;
            for (uint32_t p = 0u; p < n_probes; ++p) {
              if (effective_alphas[p] != 0.0) {
                d += (effective_alphas[p] * delta_scale) *
                     static_cast<double>(probes_[p].vector_ptr[i]);
              }
            }
            const double updated = static_cast<double>(hidden[i]) + d;
            hidden[i] = static_cast<float>(updated);
            lane_p2 += updated * updated;
          }
          wave_p2 += lane_p2;
        }
        scratch_.post_norm2_waves[wave] = wave_p2;
        post_norm2 += wave_p2;
      }

      double post_norm = std::sqrt(post_norm2);
      if (preserve_norm && hidden_norm_before > eps && post_norm > eps) {
        const double rescale = hidden_norm_before / post_norm;
        double rescaled_norm2 = 0.0;
        for (uint32_t i = 0u; i < config_.d_model; ++i) {
          const double v = static_cast<double>(hidden[i]) * rescale;
          hidden[i] = static_cast<float>(v);
          rescaled_norm2 += v * v;
        }
        post_norm = std::sqrt(rescaled_norm2);
        summary.norm_preserved = 1u;
      }

      summary.steering_applied      = 1u;
      summary.applied_delta_l2_norm = raw_delta_norm * delta_scale;
      summary.hidden_l2_norm_after  = post_norm;
    }

    // Phase 4: Emit sparse 32-byte ring events for triggered/transitioned/guarded probes
    for (uint32_t p = 0u; p < n_probes; ++p) {
      const ProbeDescriptor& desc = probes_[p];
      ProbeEvaluationResult& eval = local_evals[p];
      if (!desc.enabled || desc.vector_ptr == nullptr ||
          layer_idx < desc.min_layer || layer_idx > desc.max_layer) {
        if (out_results != nullptr) {
          (*out_results)[p] = eval;
        }
        continue;
      }

      const bool should_emit =
          (eval.threshold_crossed != 0u) ||
          (config_.emit_on_transition != 0u && eval.state_transitioned != 0u) ||
          (eval.non_finite_detected != 0u);

      if (should_emit) {
        uint8_t flags = kFlagNone;
        if (eval.threshold_crossed != 0u) {
          flags |= kFlagThresholdCrossed;
        }
        if (eval.state_transitioned != 0u) {
          flags |= kFlagStateTransition;
        }
        if (will_steer && effective_alphas[p] != 0.0) {
          flags |= kFlagSteeringApplied;
          if (summary.norm_clamped != 0u) {
            flags |= kFlagNormClamped;
          }
          if (summary.norm_preserved != 0u) {
            flags |= kFlagNormPreserved;
          }
        }
        if (eval.non_finite_detected != 0u || summary.non_finite_guarded != 0u) {
          flags |= kFlagNonFiniteGuarded;
        }

        MonitorEventRecord rec{};
        rec.token_pos      = token_pos;
        rec.layer_idx      = layer_idx;
        rec.probe_id       = desc.probe_id;
        rec.flags          = flags;
        rec.prev_state     = static_cast<uint8_t>(eval.prev_state);
        rec.next_state     = static_cast<uint8_t>(eval.next_state);
        rec.metric_kind    = static_cast<uint8_t>(desc.metric_kind);
        rec.mode           = static_cast<uint8_t>(MonitorOperatingMode::kOnlineSteering);
        rec.score          = static_cast<float>(eval.score);
        rec.dot_product    = static_cast<float>(eval.dot_product);
        rec.hidden_l2_norm = static_cast<float>(hidden_norm_before);
        rec.applied_alpha  = (will_steer && effective_alphas[p] != 0.0)
                                 ? static_cast<float>(effective_alphas[p] * delta_scale)
                                 : 0.0f;
        ring_.push_overwrite(rec);

        eval.event_emitted = 1u;
        summary.events_emitted += 1u;
      }

      if (out_results != nullptr) {
        (*out_results)[p] = eval;
      }
    }

    return summary;
  }

 private:
  alignas(16) OnlineMonitorConfig config_{};
  alignas(16) std::array<ProbeDescriptor, kMaxProbes> probes_{};
  alignas(16) std::array<ProbeRuntimeState, kMaxProbes> states_{};
  alignas(16) WgpReductionScratch scratch_{};
  alignas(16) MonitorRingBuffer<RingCapacity> ring_{};
};

} // namespace strata::r24::gpu_mcu
