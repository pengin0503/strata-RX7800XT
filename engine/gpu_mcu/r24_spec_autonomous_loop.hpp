#pragma once

// =============================================================================
// strata-RX7800XT :: R24 GPU-MCU Phase 3 (Track B Opt-In)
// Lane 08: Autonomous Speculative Decoding Loop
//
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, 30 WGP / 60 CU, Wave32,
//         64 KiB CTA-LDS cap, Ubuntu 24.04.5 LTS, ROCm 10.2)
//
// Hard Invariants:
//   - Track B opt-in default-OFF (enable_track_b_spec_loop == false by default)
//   - alignas(16) on all GPU-MCU ABI / shared descriptor / table structures
//   - ZERO static environment-variable caching
//   - ZERO raw environment-variable integer parsing
//   - ZERO unsafe Wave32 DPP bound-control disablement
// =============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <type_traits>
#include <vector>

namespace strata::r24::gpu_mcu {

// -----------------------------------------------------------------------------
// RDNA3 (gfx1101) & Phase 3 Autonomous Loop Constants
// -----------------------------------------------------------------------------
inline constexpr uint32_t kGfx1101WgpCount = 30;
inline constexpr uint32_t kGfx1101CuCount = 60;
inline constexpr uint32_t kGfx1101WaveSize = 32;
inline constexpr uint32_t kGfx1101CtaLdsCapBytes = 65536;  // 64 KiB
inline constexpr uint32_t kControlWgpIndex = 0;
inline constexpr uint32_t kWorkerWgpCount = kGfx1101WgpCount - 1;

inline constexpr uint32_t kBurstLimitMin = 1;
inline constexpr uint32_t kBurstLimitMax = 256;
inline constexpr uint32_t kBurstLimitDefault = 8;

inline constexpr uint32_t kMaxDraftK = 16;
inline constexpr uint32_t kMaxTreeNodes = 32;  // 1 Wave32 lane per verify node

inline constexpr uint32_t kShadowRingCapacity = 16384;
inline constexpr uint32_t kShadowRingMask = kShadowRingCapacity - 1;
inline constexpr uint32_t kShadowNumBuckets = 16384;
inline constexpr uint32_t kShadowBucketMask = kShadowNumBuckets - 1;
inline constexpr uint32_t kShadowWays = 4;

// -----------------------------------------------------------------------------
// FSM States & Token Source Metadata
// -----------------------------------------------------------------------------
enum class SpecLoopState : uint32_t {
  IDLE = 0,
  CHECK_COPY_MODE = 1,
  DRAFT_STEP = 2,
  DISPATCH_VERIFY = 3,
  BG0_SHADOW_UPDATE = 4,
  ACCEPT_AND_RESCUE = 5,
  BURST_COMPLETE = 6
};

enum class DraftTokenSource : uint8_t {
  DRAFT_MODEL = 0,
  SHADOW_FULL_SKIP = 1,
  SHADOW_REPLACE = 2,
  SHADOW_EXTEND = 3,
  TOP2_SIBLING = 4
};

// -----------------------------------------------------------------------------
// Configuration (Track B Opt-In Default-OFF, alignas(16))
// -----------------------------------------------------------------------------
struct alignas(16) SpecAutonomousConfig {
  // Hard invariant: Track B opt-in MUST default to OFF.
  bool enable_track_b_spec_loop = false;
  bool enable_dynamic_k = true;
  bool enable_shadow_ngram = true;
  bool enable_top2_minitree = true;

  bool constrained_sampling = false;  // Disables Top-2 mini-tree when true
  bool greedy_mode = true;
  uint8_t reserved_flags[2] = {0, 0};

  uint32_t burst_limit = kBurstLimitDefault;  // Clamped to [1, 256]
  uint32_t k_max = 6;                         // Clamped to [1, kMaxDraftK]
  uint32_t k_mid = 3;                         // Cap when th1 <= margin < th3
  uint32_t copy_mode_trigger_streak = 2;      // 2 consecutive full-accept rounds

  uint32_t ngram_max_extend = 4;              // Max tokens added on Dynamic K cutoff
  float th1 = 1.0f;                           // Dynamic K immediate cutoff margin
  float th3 = 3.0f;                           // Dynamic K high-confidence margin
  float top2_th = 1.5f;                       // Low-margin Top-2 sibling threshold

  float ngram_replace_th = 1.0f;              // Low-margin Shadow N-gram replace threshold
  float temperature = 1.0f;                   // Stochastic softmax temperature
  uint64_t rng_seed = 0x57A7A024BEEF0008ULL;  // Deterministic GPU-MCU PRNG seed

  [[nodiscard]] constexpr uint32_t clamped_burst_limit() const noexcept {
    if (burst_limit < kBurstLimitMin) return kBurstLimitMin;
    if (burst_limit > kBurstLimitMax) return kBurstLimitMax;
    return burst_limit;
  }

  [[nodiscard]] constexpr uint32_t clamped_k_max() const noexcept {
    if (k_max < 1) return 1;
    if (k_max > kMaxDraftK) return kMaxDraftK;
    return k_max;
  }

  [[nodiscard]] constexpr uint32_t clamped_k_mid() const noexcept {
    const uint32_t km = clamped_k_max();
    if (k_mid < 1) return 1;
    if (k_mid > km) return km;
    return k_mid;
  }
};

static_assert(alignof(SpecAutonomousConfig) >= 16,
              "SpecAutonomousConfig must be 16-byte aligned");
static_assert(std::is_trivially_copyable_v<SpecAutonomousConfig>,
              "SpecAutonomousConfig must be trivially copyable for GPU-MCU");

// -----------------------------------------------------------------------------
// Draft HeadScreen Result (alignas(16))
// -----------------------------------------------------------------------------
struct alignas(16) HeadScreenResult {
  int32_t tok1 = 0;
  int32_t tok2 = 0;
  float v1 = 0.0f;
  float v2 = 0.0f;

  [[nodiscard]] constexpr float margin() const noexcept { return v1 - v2; }
};

static_assert(alignof(HeadScreenResult) >= 16 && sizeof(HeadScreenResult) == 16);

// -----------------------------------------------------------------------------
// Verify Mini-Tree Node (alignas(16))
// -----------------------------------------------------------------------------
struct alignas(16) VerifyTreeNode {
  int32_t token_id = 0;
  int32_t parent_idx = -1;       // -1 => attaches to current committed prefix
  uint32_t rope_pos = 0;         // Identical RoPE position for tok1 & tok2 siblings
  uint32_t verify_row = 0;       // Row in verify batch / scratch hidden & KV buffer

  uint32_t attn_mask = 0;        // Bitmask of ancestor nodes visible in verify tree
  float proposal_prob = 1.0f;    // Exact proposal probability q1(x1) or q2(x2)
  uint8_t step_index = 0;        // Logical draft step [0..kMaxDraftK-1]
  uint8_t is_top2_sibling = 0;   // 0 = main path, 1 = sibling branch leaf
  uint8_t source = 0;            // DraftTokenSource
  uint8_t is_one_hot_prop = 0;   // 1 if deterministic (e.g. Shadow N-gram) proposal
  uint32_t reserved = 0;
};

static_assert(alignof(VerifyTreeNode) >= 16 && sizeof(VerifyTreeNode) == 32);
static_assert(std::is_trivially_copyable_v<VerifyTreeNode>);

// -----------------------------------------------------------------------------
// KV-Slot & Hidden-Row Rescue Plan (alignas(16))
// -----------------------------------------------------------------------------
struct alignas(16) KvRescueCopyOp {
  uint32_t src_verify_row = 0;
  uint32_t dst_kv_slot = 0;
  uint32_t rope_pos = 0;
  int32_t token_id = 0;
};

static_assert(alignof(KvRescueCopyOp) >= 16 && sizeof(KvRescueCopyOp) == 16);

struct alignas(16) KvRescuePlan {
  uint32_t num_copies = 0;
  uint32_t final_kv_len = 0;
  uint32_t rescued_hidden_row = 0;
  uint32_t bonus_rope_pos = 0;
  int32_t bonus_token_id = -1;
  uint8_t used_top2_rescue = 0;
  uint8_t has_rescued_hidden = 0;
  uint8_t has_bonus_token = 0;
  uint8_t reserved = 0;
  uint64_t reserved_pad = 0;
  std::array<KvRescueCopyOp, kMaxDraftK + 1> copies{};
};

static_assert(alignof(KvRescuePlan) >= 16);
static_assert(std::is_trivially_copyable_v<KvRescuePlan>);

// -----------------------------------------------------------------------------
// Telemetry & Performance Counters (alignas(16))
// -----------------------------------------------------------------------------
struct alignas(16) SpecTelemetry {
  uint64_t rounds_executed = 0;
  uint64_t host_roundtrips_in_loop = 0;  // Always 0 inside autonomous burst
  uint64_t total_tokens_emitted = 0;
  uint64_t total_draft_steps_run = 0;

  uint64_t total_draft_steps_saved_dynamic_k = 0;
  uint64_t total_draft_steps_skipped_full_skip = 0;
  uint64_t dynamic_k_early_cutoffs = 0;
  uint64_t ngram_full_skip_hits = 0;

  uint64_t ngram_replace_hits = 0;
  uint64_t ngram_extend_hits = 0;
  uint64_t ngram_extend_tokens = 0;
  uint64_t top2_branches_emitted = 0;

  uint64_t top2_rescues_succeeded = 0;
  uint64_t full_accept_rounds = 0;
  uint64_t bg0_shadow_updates = 0;
  uint64_t fallback_single_steps = 0;
};

static_assert(alignof(SpecTelemetry) >= 16);
static_assert(std::is_trivially_copyable_v<SpecTelemetry>);

// -----------------------------------------------------------------------------
// Deterministic GPU-MCU PRNG (SplitMix64)
// -----------------------------------------------------------------------------
struct alignas(16) SplitMix64Rng {
  uint64_t state = 0x57A7A024BEEF0008ULL;
  uint64_t pad = 0;

  explicit constexpr SplitMix64Rng(uint64_t seed = 0x57A7A024BEEF0008ULL) noexcept
      : state(seed), pad(0) {}

  [[nodiscard]] constexpr uint64_t next_u64() noexcept {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }

  // Uniform double in [0, 1) with 53 bits of precision
  [[nodiscard]] double next_uniform01() noexcept {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }
};

static_assert(alignof(SplitMix64Rng) >= 16 && sizeof(SplitMix64Rng) == 16);

// -----------------------------------------------------------------------------
// Verify-Shadow N-gram Table (Control WGP bg0 Resident)
//   - 16,384-entry token ring buffer (64 KiB)
//   - 16,384-bucket x 4-way 3-gram/4-gram hash table (1 MiB)
//   - Total footprint: ~1.06 MiB (fits in RX 7800 XT 64 MiB Infinity Cache)
// -----------------------------------------------------------------------------
struct alignas(16) ShadowNgramEntry {
  uint64_t tag = 0;
  uint32_t ring_next_pos = 0;  // Ring index of first continuation token
  uint16_t epoch = 0;          // LRU/clock generation
  uint8_t gram_order = 0;      // 0 = empty, 3 = 3-gram, 4 = 4-gram
  uint8_t valid = 0;
};

static_assert(alignof(ShadowNgramEntry) >= 16 && sizeof(ShadowNgramEntry) == 16);
static_assert(std::is_trivially_copyable_v<ShadowNgramEntry>);

struct alignas(16) ShadowNgramBucket {
  std::array<ShadowNgramEntry, kShadowWays> ways{};
};

static_assert(alignof(ShadowNgramBucket) >= 16 && sizeof(ShadowNgramBucket) == 64);

class ShadowNgramTable {
 public:
  ShadowNgramTable() : buckets_(kShadowNumBuckets) { reset(); }

  void reset() {
    ring_.fill(-1);
    for (auto& b : buckets_) {
      b = ShadowNgramBucket{};
    }
    total_written_ = 0;
    epoch_ = 1;
    consecutive_full_accepts_ = 0;
    copy_mode_active_ = false;
  }

  // Called in Control WGP during bg0 (concurrent with Worker Target Verify).
  void bg0_ingest_tokens(const int32_t* tokens, size_t count) {
    if (!tokens || count == 0) return;
    for (size_t i = 0; i < count; ++i) {
      const uint64_t write_idx = total_written_;
      ring_[write_idx & kShadowRingMask] = tokens[i];
      ++total_written_;

      // Now ring holds tokens [0 .. total_written_ - 1].
      // If we have at least 4 tokens, the 3-gram ending at (write_idx - 1)
      // predicts token at write_idx.
      if (total_written_ >= 4) {
        insert_ngram_at(write_idx, 3);
      }
      // If we have at least 5 tokens, the 4-gram ending at (write_idx - 1)
      // predicts token at write_idx.
      if (total_written_ >= 5) {
        insert_ngram_at(write_idx, 4);
      }
    }
  }

  // Updates copy_mode state after each Verify+Accept round.
  void on_round_result(bool full_accept, uint32_t trigger_streak) noexcept {
    if (full_accept) {
      ++consecutive_full_accepts_;
      if (consecutive_full_accepts_ >= trigger_streak) {
        copy_mode_active_ = true;
      }
    } else {
      consecutive_full_accepts_ = 0;
      copy_mode_active_ = false;
    }
  }

  [[nodiscard]] bool is_copy_mode() const noexcept { return copy_mode_active_; }
  [[nodiscard]] uint32_t consecutive_full_accepts() const noexcept {
    return consecutive_full_accepts_;
  }
  [[nodiscard]] uint64_t total_written() const noexcept { return total_written_; }

  // Looks up continuation tokens for the suffix of `context`.
  // Prefers 4-gram match for precision, falls back to 3-gram match for recall.
  // Verifies exact token match in the ring buffer to guarantee zero collision errors.
  [[nodiscard]] uint32_t lookup_continuation(const int32_t* context,
                                             size_t context_len,
                                             int32_t* out_tokens,
                                             uint32_t max_tokens,
                                             uint8_t* matched_order = nullptr) const noexcept {
    if (!context || !out_tokens || max_tokens == 0 || total_written_ < 4) {
      return 0;
    }
    if (context_len >= 4) {
      const uint32_t n4 = lookup_order(context + (context_len - 4), 4, out_tokens, max_tokens);
      if (n4 > 0) {
        if (matched_order) *matched_order = 4;
        return n4;
      }
    }
    if (context_len >= 3) {
      const uint32_t n3 = lookup_order(context + (context_len - 3), 3, out_tokens, max_tokens);
      if (n3 > 0) {
        if (matched_order) *matched_order = 3;
        return n3;
      }
    }
    return 0;
  }

  [[nodiscard]] static constexpr size_t memory_footprint_bytes() noexcept {
    return sizeof(std::array<int32_t, kShadowRingCapacity>) +
           static_cast<size_t>(kShadowNumBuckets) * sizeof(ShadowNgramBucket);
  }

 private:
  [[nodiscard]] static uint64_t hash_ngram(const int32_t* gram, uint8_t order) noexcept {
    uint64_t h = (order == 4) ? 0xCBF29CE484222325ULL : 0x84222325CBF29CE4ULL;
    for (uint8_t i = 0; i < order; ++i) {
      const uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(gram[i]));
      h ^= x + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
      h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return h;
  }

  void insert_ngram_at(uint64_t next_abs_pos, uint8_t order) noexcept {
    int32_t gram[4] = {0, 0, 0, 0};
    const uint64_t start_abs = next_abs_pos - order;
    for (uint8_t i = 0; i < order; ++i) {
      gram[i] = ring_[(start_abs + i) & kShadowRingMask];
    }
    const uint64_t h = hash_ngram(gram, order);
    const uint32_t bucket_idx = static_cast<uint32_t>(h & kShadowBucketMask);
    auto& bucket = buckets_[bucket_idx];

    ++epoch_;
    if (epoch_ == 0) epoch_ = 1;

    // 1. Update matching tag + order if present.
    for (uint32_t w = 0; w < kShadowWays; ++w) {
      auto& e = bucket.ways[w];
      if (e.valid && e.gram_order == order && e.tag == h) {
        e.ring_next_pos = static_cast<uint32_t>(next_abs_pos & kShadowRingMask);
        e.epoch = epoch_;
        return;
      }
    }
    // 2. Otherwise pick empty way or oldest way (LRU).
    uint32_t victim = 0;
    uint16_t min_delta = 0;
    bool found_empty = false;
    for (uint32_t w = 0; w < kShadowWays; ++w) {
      const auto& e = bucket.ways[w];
      if (!e.valid) {
        victim = w;
        found_empty = true;
        break;
      }
      const uint16_t age = static_cast<uint16_t>(epoch_ - e.epoch);
      if (age >= min_delta) {
        min_delta = age;
        victim = w;
      }
    }
    (void)found_empty;
    auto& dst = bucket.ways[victim];
    dst.tag = h;
    dst.ring_next_pos = static_cast<uint32_t>(next_abs_pos & kShadowRingMask);
    dst.epoch = epoch_;
    dst.gram_order = order;
    dst.valid = 1;
  }

  [[nodiscard]] uint32_t lookup_order(const int32_t* gram,
                                      uint8_t order,
                                      int32_t* out_tokens,
                                      uint32_t max_tokens) const noexcept {
    const uint64_t h = hash_ngram(gram, order);
    const uint32_t bucket_idx = static_cast<uint32_t>(h & kShadowBucketMask);
    const auto& bucket = buckets_[bucket_idx];

    const uint64_t ring_valid_len =
        (total_written_ < kShadowRingCapacity) ? total_written_ : kShadowRingCapacity;
    const uint32_t write_head = static_cast<uint32_t>(total_written_ & kShadowRingMask);

    // Search all 4 ways; prefer most recent exact match.
    int best_way = -1;
    uint16_t best_age = std::numeric_limits<uint16_t>::max();
    for (uint32_t w = 0; w < kShadowWays; ++w) {
      const auto& e = bucket.ways[w];
      if (!e.valid || e.gram_order != order || e.tag != h) continue;

      // Verify exact n-gram tokens immediately preceding ring_next_pos.
      bool exact = true;
      for (uint8_t i = 0; i < order; ++i) {
        const uint32_t pos = (e.ring_next_pos + kShadowRingCapacity - order + i) & kShadowRingMask;
        if (ring_[pos] != gram[i]) {
          exact = false;
          break;
        }
      }
      if (!exact) continue;

      const uint16_t age = static_cast<uint16_t>(epoch_ - e.epoch);
      if (best_way < 0 || age < best_age) {
        best_way = static_cast<int>(w);
        best_age = age;
      }
    }

    if (best_way < 0) return 0;

    const uint32_t next_pos = bucket.ways[static_cast<size_t>(best_way)].ring_next_pos;
    // Distance available before hitting the current write head.
    const uint32_t avail = (write_head + kShadowRingCapacity - next_pos) & kShadowRingMask;
    if (avail == 0 || avail >= ring_valid_len) {
      // Fallback: at least 1 token if ring_next_pos is valid and not overwritten.
      if (ring_[next_pos] < 0) return 0;
      out_tokens[0] = ring_[next_pos];
      return 1;
    }

    const uint32_t to_copy = std::min(max_tokens, avail);
    for (uint32_t i = 0; i < to_copy; ++i) {
      const int32_t tok = ring_[(next_pos + i) & kShadowRingMask];
      if (tok < 0) return i;
      out_tokens[i] = tok;
    }
    return to_copy;
  }

  std::array<int32_t, kShadowRingCapacity> ring_{};
  std::vector<ShadowNgramBucket> buckets_;
  uint64_t total_written_ = 0;
  uint16_t epoch_ = 1;
  uint32_t consecutive_full_accepts_ = 0;
  bool copy_mode_active_ = false;
};

// -----------------------------------------------------------------------------
// Exact Mathematical Utilities (HeadScreen, Softmax, Residual Rejection, KLD)
// -----------------------------------------------------------------------------
[[nodiscard]] inline HeadScreenResult head_screen_top2(const float* logits, size_t vocab_size) {
  HeadScreenResult res{};
  if (!logits || vocab_size == 0) return res;
  if (vocab_size == 1) {
    res.tok1 = 0;
    res.tok2 = 0;
    res.v1 = logits[0];
    res.v2 = -std::numeric_limits<float>::infinity();
    return res;
  }
  float best1 = -std::numeric_limits<float>::infinity();
  float best2 = -std::numeric_limits<float>::infinity();
  int32_t idx1 = 0;
  int32_t idx2 = 1;
  for (size_t i = 0; i < vocab_size; ++i) {
    const float v = logits[i];
    if (v > best1) {
      best2 = best1;
      idx2 = idx1;
      best1 = v;
      idx1 = static_cast<int32_t>(i);
    } else if (v > best2) {
      best2 = v;
      idx2 = static_cast<int32_t>(i);
    }
  }
  res.tok1 = idx1;
  res.tok2 = idx2;
  res.v1 = best1;
  res.v2 = best2;
  return res;
}

inline void softmax_to_double(const float* logits,
                              size_t vocab_size,
                              float temperature,
                              std::vector<double>& out_probs) {
  out_probs.resize(vocab_size);
  if (vocab_size == 0) return;
  const double inv_t = (temperature > 1e-6f) ? (1.0 / static_cast<double>(temperature)) : 1.0;
  double max_val = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < vocab_size; ++i) {
    const double s = static_cast<double>(logits[i]) * inv_t;
    if (s > max_val) max_val = s;
  }
  double sum = 0.0;
  for (size_t i = 0; i < vocab_size; ++i) {
    const double e = std::exp(static_cast<double>(logits[i]) * inv_t - max_val);
    out_probs[i] = e;
    sum += e;
  }
  const double inv_sum = (sum > 0.0) ? (1.0 / sum) : (1.0 / static_cast<double>(vocab_size));
  for (size_t i = 0; i < vocab_size; ++i) {
    out_probs[i] *= inv_sum;
  }
}

[[nodiscard]] inline int32_t sample_categorical(const std::vector<double>& probs,
                                                SplitMix64Rng& rng) noexcept {
  if (probs.empty()) return 0;
  const double u = rng.next_uniform01();
  double cdf = 0.0;
  for (size_t i = 0; i < probs.size(); ++i) {
    cdf += probs[i];
    if (u < cdf) return static_cast<int32_t>(i);
  }
  return static_cast<int32_t>(probs.size() - 1);
}

// Computes exact residual distribution: p_res(x) = max(0, p(x) - q(x)) / Z.
// Returns Z (total rejection probability mass).
[[nodiscard]] inline double compute_residual_distribution(const std::vector<double>& p,
                                                          const std::vector<double>& q,
                                                          std::vector<double>& out_res) {
  const size_t n = p.size();
  out_res.resize(n);
  double z = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double d = p[i] - q[i];
    const double pos = (d > 0.0) ? d : 0.0;
    out_res[i] = pos;
    z += pos;
  }
  if (z > 0.0) {
    const double inv_z = 1.0 / z;
    for (size_t i = 0; i < n; ++i) {
      out_res[i] *= inv_z;
    }
  }
  return z;
}

// Analytical marginal distribution of 1-branch or 2-branch SpecInfer rejection sampling.
// Used for exact KLD verification (< 1e-12) against target p.
[[nodiscard]] inline std::vector<double> analytical_marginal_distribution(
    const std::vector<double>& p,
    const std::vector<double>& q1,
    const std::vector<double>* q2_optional = nullptr) {
  const size_t n = p.size();
  std::vector<double> marginal(n, 0.0);
  std::vector<double> res1(n, 0.0);
  const double r1 = compute_residual_distribution(p, q1, res1);

  if (!q2_optional) {
    for (size_t i = 0; i < n; ++i) {
      marginal[i] = std::min(p[i], q1[i]) + r1 * res1[i];
    }
    return marginal;
  }

  const auto& q2 = *q2_optional;
  std::vector<double> res2(n, 0.0);
  const double r2 = compute_residual_distribution(res1, q2, res2);
  for (size_t i = 0; i < n; ++i) {
    const double branch1 = std::min(p[i], q1[i]);
    const double branch2_and_fallback = std::min(res1[i], q2[i]) + r2 * res2[i];
    marginal[i] = branch1 + r1 * branch2_and_fallback;
  }
  return marginal;
}

[[nodiscard]] inline double compute_kl_divergence(const std::vector<double>& p,
                                                  const std::vector<double>& q) noexcept {
  const size_t n = std::min(p.size(), q.size());
  double kld = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (p[i] > 0.0) {
      if (q[i] <= 0.0) return std::numeric_limits<double>::infinity();
      kld += p[i] * std::log(p[i] / q[i]);
    }
  }
  return (kld < 0.0 && kld > -1e-15) ? 0.0 : kld;
}

// -----------------------------------------------------------------------------
// Burst Execution Output
// -----------------------------------------------------------------------------
struct BurstResult {
  std::vector<int32_t> emitted_tokens;
  SpecLoopState final_state = SpecLoopState::IDLE;
  KvRescuePlan last_rescue_plan{};
  SpecTelemetry telemetry{};
  bool hit_eos = false;
};

// -----------------------------------------------------------------------------
// Phase 3 Autonomous Speculative Decoding Loop Engine
//   - FSM: CHECK_COPY_MODE -> DRAFT_STEP -> DISPATCH_VERIFY
//          -> BG0_SHADOW_UPDATE -> ACCEPT_AND_RESCUE -> (loop up to burst_limit)
//   - 0 host roundtrips per round inside the burst
// -----------------------------------------------------------------------------
class AutonomousSpecLoopEngine {
 public:
  explicit AutonomousSpecLoopEngine(const SpecAutonomousConfig& cfg = SpecAutonomousConfig{})
      : config_(cfg), rng_(cfg.rng_seed) {}

  void set_config(const SpecAutonomousConfig& cfg) {
    config_ = cfg;
    rng_ = SplitMix64Rng(cfg.rng_seed);
  }

  [[nodiscard]] const SpecAutonomousConfig& config() const noexcept { return config_; }
  [[nodiscard]] const SpecTelemetry& telemetry() const noexcept { return telemetry_; }
  [[nodiscard]] ShadowNgramTable& shadow_table() noexcept { return shadow_table_; }
  [[nodiscard]] const ShadowNgramTable& shadow_table() const noexcept { return shadow_table_; }

  void reset_session(const std::vector<int32_t>& prompt_tokens) {
    telemetry_ = SpecTelemetry{};
    shadow_table_.reset();
    rng_ = SplitMix64Rng(config_.rng_seed);
    state_ = SpecLoopState::IDLE;
    if (!prompt_tokens.empty()) {
      shadow_table_.bg0_ingest_tokens(prompt_tokens.data(), prompt_tokens.size());
    }
  }

  // Runs an autonomous burst of up to config_.clamped_burst_limit() rounds
  // with 0 host roundtrips per round.
  //
  // Callbacks:
  //   draft_logits_fn(const std::vector<int32_t>& seq, std::vector<float>& out_logits)
  //       Computes draft model logits for the next token given `seq`.
  //   target_verify_tree_fn(const std::vector<int32_t>& prefix,
  //                         const VerifyTreeNode* nodes,
  //                         uint32_t num_nodes,
  //                         std::vector<float>& out_root_logits,
  //                         std::vector<std::vector<float>>& out_node_logits)
  //       Worker WGPs evaluate root (prefix) + all mini-tree nodes in one fused
  //       verify forward pass. `out_root_logits` is the target distribution for
  //       position `prefix.size()`; `out_node_logits[r]` is the target distribution
  //       immediately following `nodes[r]` (at RoPE position `nodes[r].rope_pos + 1`).
  //   commit_kv_fn(const KvRescuePlan& plan, const VerifyTreeNode* nodes, uint32_t num_nodes)
  //       Applies exact KV-slot & hidden-row commit/rescue for the round.
  template <typename DraftLogitsFn, typename TargetVerifyTreeFn, typename CommitKvFn>
  BurstResult run_burst(std::vector<int32_t>& sequence,
                        uint32_t max_new_tokens,
                        int32_t eos_token,
                        DraftLogitsFn&& draft_logits_fn,
                        TargetVerifyTreeFn&& target_verify_tree_fn,
                        CommitKvFn&& commit_kv_fn) {
    BurstResult result{};
    if (max_new_tokens == 0) {
      result.final_state = SpecLoopState::BURST_COMPLETE;
      result.telemetry = telemetry_;
      return result;
    }

    // Hard Invariant: Track B opt-in default-OFF.
    // When disabled, fall back to a single non-speculative target step.
    if (!config_.enable_track_b_spec_loop) {
      std::vector<float> root_logits;
      std::vector<std::vector<float>> unused_node_logits;
      target_verify_tree_fn(sequence, nullptr, 0, root_logits, unused_node_logits);
      const int32_t next_tok = select_from_target_logits(root_logits);
      sequence.push_back(next_tok);
      result.emitted_tokens.push_back(next_tok);
      ++telemetry_.fallback_single_steps;
      ++telemetry_.total_tokens_emitted;
      result.hit_eos = (eos_token >= 0 && next_tok == eos_token);
      result.final_state = SpecLoopState::BURST_COMPLETE;
      result.telemetry = telemetry_;
      return result;
    }

    const uint32_t burst_rounds = config_.clamped_burst_limit();
    const uint32_t k_max = config_.clamped_k_max();
    const uint32_t k_mid = config_.clamped_k_mid();

    std::vector<int32_t> draft_seq;
    std::vector<float> draft_logits;
    std::vector<double> draft_probs_main;
    std::vector<double> draft_probs_q2;
    std::vector<std::vector<double>> step_q1_probs(kMaxDraftK);
    std::vector<std::vector<double>> step_q2_probs(kMaxDraftK);

    std::array<VerifyTreeNode, kMaxTreeNodes> tree_nodes{};
    std::array<int32_t, kMaxDraftK> main_node_idx{};
    std::array<int32_t, kMaxDraftK> sibling_node_idx{};

    std::vector<float> root_target_logits;
    std::vector<std::vector<float>> node_target_logits;
    std::vector<double> target_p;
    std::vector<double> res1;
    std::vector<double> res2;
    std::vector<int32_t> pending_bg0_tokens;

    for (uint32_t round = 0; round < burst_rounds; ++round) {
      if (result.emitted_tokens.size() >= max_new_tokens || result.hit_eos) {
        break;
      }

      const uint32_t remaining_budget =
          max_new_tokens - static_cast<uint32_t>(result.emitted_tokens.size());
      const uint32_t round_k_cap = std::min(k_max, remaining_budget);

      uint32_t num_nodes = 0;
      uint32_t num_main_steps = 0;
      main_node_idx.fill(-1);
      sibling_node_idx.fill(-1);

      const uint32_t base_rope_pos = static_cast<uint32_t>(sequence.size());
      bool did_full_skip = false;

      // -----------------------------------------------------------------------
      // FSM State 1: CHECK_COPY_MODE (ShadowNgramTable full_skip)
      // -----------------------------------------------------------------------
      state_ = SpecLoopState::CHECK_COPY_MODE;
      if (config_.enable_shadow_ngram && shadow_table_.is_copy_mode()) {
        std::array<int32_t, kMaxDraftK> ng_tokens{};
        const uint32_t matched = shadow_table_.lookup_continuation(
            sequence.data(), sequence.size(), ng_tokens.data(), round_k_cap);
        if (matched > 0) {
          did_full_skip = true;
          ++telemetry_.ngram_full_skip_hits;
          telemetry_.total_draft_steps_skipped_full_skip += matched;

          int32_t parent = -1;
          uint32_t mask = 0;
          for (uint32_t s = 0; s < matched && num_nodes < kMaxTreeNodes; ++s) {
            VerifyTreeNode node{};
            node.token_id = ng_tokens[s];
            node.parent_idx = parent;
            node.rope_pos = base_rope_pos + s;
            node.verify_row = num_nodes;
            mask |= (1U << num_nodes);
            node.attn_mask = mask;
            node.proposal_prob = 1.0f;
            node.step_index = static_cast<uint8_t>(s);
            node.is_top2_sibling = 0;
            node.source = static_cast<uint8_t>(DraftTokenSource::SHADOW_FULL_SKIP);
            node.is_one_hot_prop = 1;

            tree_nodes[num_nodes] = node;
            main_node_idx[s] = static_cast<int32_t>(num_nodes);
            parent = static_cast<int32_t>(num_nodes);
            ++num_nodes;
            ++num_main_steps;
          }
        }
      }

      // -----------------------------------------------------------------------
      // FSM State 2: DRAFT_STEP (Dynamic K + Shadow Replace/Extend + Top-2 Tree)
      // -----------------------------------------------------------------------
      if (!did_full_skip) {
        state_ = SpecLoopState::DRAFT_STEP;
        draft_seq = sequence;
        int32_t parent = -1;
        uint32_t main_mask = 0;
        bool triggered_dynamic_cutoff = false;

        for (uint32_t s = 0; s < round_k_cap && num_nodes < kMaxTreeNodes; ++s) {
          draft_logits_fn(draft_seq, draft_logits);
          ++telemetry_.total_draft_steps_run;

          const HeadScreenResult hs = head_screen_top2(draft_logits.data(), draft_logits.size());
          const float margin = hs.margin();

          int32_t chosen_tok1 = hs.tok1;
          int32_t chosen_tok2 = hs.tok2;
          float prop_prob1 = 1.0f;
          float prop_prob2 = 0.0f;
          uint8_t is_one_hot = 0;
          DraftTokenSource src = DraftTokenSource::DRAFT_MODEL;

          if (!config_.greedy_mode) {
            softmax_to_double(draft_logits.data(), draft_logits.size(), config_.temperature,
                              draft_probs_main);
            step_q1_probs[s] = draft_probs_main;
            chosen_tok1 = sample_categorical(draft_probs_main, rng_);
            prop_prob1 = static_cast<float>(draft_probs_main[static_cast<size_t>(chosen_tok1)]);
          }

          // Accelerator 2 (replace): if draft confidence is low, check ShadowNgramTable.
          if (config_.enable_shadow_ngram && margin < config_.ngram_replace_th) {
            int32_t ng_tok = -1;
            if (shadow_table_.lookup_continuation(draft_seq.data(), draft_seq.size(), &ng_tok, 1) ==
                1) {
              if (ng_tok != chosen_tok1) {
                chosen_tok1 = ng_tok;
                prop_prob1 = 1.0f;
                is_one_hot = 1;
                src = DraftTokenSource::SHADOW_REPLACE;
                ++telemetry_.ngram_replace_hits;
              }
            }
          }

          // Emit main-chain node at RoPE position (base_rope_pos + s).
          const uint32_t parent_mask = main_mask;
          VerifyTreeNode main_node{};
          main_node.token_id = chosen_tok1;
          main_node.parent_idx = parent;
          main_node.rope_pos = base_rope_pos + s;
          main_node.verify_row = num_nodes;
          main_mask |= (1U << num_nodes);
          main_node.attn_mask = main_mask;
          main_node.proposal_prob = prop_prob1;
          main_node.step_index = static_cast<uint8_t>(s);
          main_node.is_top2_sibling = 0;
          main_node.source = static_cast<uint8_t>(src);
          main_node.is_one_hot_prop = is_one_hot;

          const int32_t this_main_idx = static_cast<int32_t>(num_nodes);
          tree_nodes[num_nodes] = main_node;
          main_node_idx[s] = this_main_idx;
          ++num_nodes;
          ++num_main_steps;

          // Accelerator 3: Low-Margin Top-2 Mini-Tree Verify
          // Emit tok2 as sibling leaf with identical RoPE position when
          // margin < top2_th and constrained_sampling is OFF.
          if (config_.enable_top2_minitree && !config_.constrained_sampling &&
              margin < config_.top2_th && num_nodes < kMaxTreeNodes &&
              draft_logits.size() >= 2) {
            bool can_emit_sibling = false;
            if (config_.greedy_mode) {
              if (chosen_tok2 != chosen_tok1) {
                can_emit_sibling = true;
                prop_prob2 = 1.0f;
              }
            } else {
              // Build exact conditional proposal q2(x) = q(x)/(1 - q(tok1)) for x != tok1.
              const double rem_mass =
                  is_one_hot ? 1.0
                             : (1.0 - step_q1_probs[s][static_cast<size_t>(chosen_tok1)]);
              if (rem_mass > 1e-12) {
                draft_probs_q2.resize(draft_logits.size());
                if (is_one_hot) {
                  // q1 was one-hot on chosen_tok1; use draft_probs_main renormalized w/o chosen_tok1
                  const double denom = 1.0 - draft_probs_main[static_cast<size_t>(chosen_tok1)];
                  if (denom > 1e-12) {
                    const double inv_d = 1.0 / denom;
                    for (size_t v = 0; v < draft_probs_main.size(); ++v) {
                      draft_probs_q2[v] =
                          (static_cast<int32_t>(v) == chosen_tok1) ? 0.0 : draft_probs_main[v] * inv_d;
                    }
                    can_emit_sibling = true;
                  }
                } else {
                  const double inv_rem = 1.0 / rem_mass;
                  for (size_t v = 0; v < step_q1_probs[s].size(); ++v) {
                    draft_probs_q2[v] =
                        (static_cast<int32_t>(v) == chosen_tok1) ? 0.0 : step_q1_probs[s][v] * inv_rem;
                  }
                  can_emit_sibling = true;
                }
                if (can_emit_sibling) {
                  step_q2_probs[s] = draft_probs_q2;
                  chosen_tok2 = sample_categorical(draft_probs_q2, rng_);
                  prop_prob2 = static_cast<float>(draft_probs_q2[static_cast<size_t>(chosen_tok2)]);
                }
              }
            }

            if (can_emit_sibling) {
              VerifyTreeNode sib_node{};
              sib_node.token_id = chosen_tok2;
              sib_node.parent_idx = parent;                  // Same parent as tok1
              sib_node.rope_pos = base_rope_pos + s;         // Identical RoPE position
              sib_node.verify_row = num_nodes;
              sib_node.attn_mask = parent_mask | (1U << num_nodes);  // Attends to ancestors + self only
              sib_node.proposal_prob = prop_prob2;
              sib_node.step_index = static_cast<uint8_t>(s);
              sib_node.is_top2_sibling = 1;
              sib_node.source = static_cast<uint8_t>(DraftTokenSource::TOP2_SIBLING);
              sib_node.is_one_hot_prop = 0;

              tree_nodes[num_nodes] = sib_node;
              sibling_node_idx[s] = static_cast<int32_t>(num_nodes);
              ++num_nodes;
              ++telemetry_.top2_branches_emitted;
            }
          }

          draft_seq.push_back(chosen_tok1);
          parent = this_main_idx;

          // Accelerator 1: Dynamic K Early Cutoff
          if (config_.enable_dynamic_k && (s + 1 < round_k_cap)) {
            const bool low_conf_cutoff = (margin < config_.th1);
            const bool mid_conf_cutoff = (margin < config_.th3 && (s + 1) >= k_mid);
            if (low_conf_cutoff || mid_conf_cutoff) {
              triggered_dynamic_cutoff = true;
              ++telemetry_.dynamic_k_early_cutoffs;
              telemetry_.total_draft_steps_saved_dynamic_k += (round_k_cap - (s + 1));
              break;
            }
          }
        }

        // Accelerator 2 (extend): on Dynamic K cutoff, extend with ShadowNgramTable
        // at zero extra draft model cost.
        if (triggered_dynamic_cutoff && config_.enable_shadow_ngram &&
            num_main_steps < round_k_cap && config_.ngram_max_extend > 0) {
          const uint32_t can_add =
              std::min(config_.ngram_max_extend, round_k_cap - num_main_steps);
          std::array<int32_t, kMaxDraftK> ext_tokens{};
          const uint32_t ext_n = shadow_table_.lookup_continuation(
              draft_seq.data(), draft_seq.size(), ext_tokens.data(), can_add);
          if (ext_n > 0) {
            ++telemetry_.ngram_extend_hits;
            telemetry_.ngram_extend_tokens += ext_n;
            for (uint32_t e = 0; e < ext_n && num_nodes < kMaxTreeNodes; ++e) {
              const uint32_t s = num_main_steps;
              VerifyTreeNode ext_node{};
              ext_node.token_id = ext_tokens[e];
              ext_node.parent_idx = parent;
              ext_node.rope_pos = base_rope_pos + s;
              ext_node.verify_row = num_nodes;
              main_mask |= (1U << num_nodes);
              ext_node.attn_mask = main_mask;
              ext_node.proposal_prob = 1.0f;
              ext_node.step_index = static_cast<uint8_t>(s);
              ext_node.is_top2_sibling = 0;
              ext_node.source = static_cast<uint8_t>(DraftTokenSource::SHADOW_EXTEND);
              ext_node.is_one_hot_prop = 1;

              tree_nodes[num_nodes] = ext_node;
              main_node_idx[s] = static_cast<int32_t>(num_nodes);
              parent = static_cast<int32_t>(num_nodes);
              ++num_nodes;
              ++num_main_steps;
            }
          }
        }
      }

      // -----------------------------------------------------------------------
      // FSM State 3: DISPATCH_VERIFY (Worker WGPs evaluate mini-tree in 1 pass)
      // -----------------------------------------------------------------------
      state_ = SpecLoopState::DISPATCH_VERIFY;
      target_verify_tree_fn(sequence, tree_nodes.data(), num_nodes, root_target_logits,
                            node_target_logits);

      // -----------------------------------------------------------------------
      // FSM State 4: BG0_SHADOW_UPDATE (Control WGP updates ShadowNgramTable
      //              concurrently while Workers run Verify)
      // -----------------------------------------------------------------------
      state_ = SpecLoopState::BG0_SHADOW_UPDATE;
      if (config_.enable_shadow_ngram && !pending_bg0_tokens.empty()) {
        shadow_table_.bg0_ingest_tokens(pending_bg0_tokens.data(), pending_bg0_tokens.size());
        pending_bg0_tokens.clear();
        ++telemetry_.bg0_shadow_updates;
      }

      // -----------------------------------------------------------------------
      // FSM State 5: ACCEPT_AND_RESCUE (Exact Greedy / Stochastic + Top-2 Rescue)
      // -----------------------------------------------------------------------
      state_ = SpecLoopState::ACCEPT_AND_RESCUE;
      KvRescuePlan rescue_plan{};
      rescue_plan.num_copies = 0;
      rescue_plan.used_top2_rescue = 0;
      rescue_plan.has_rescued_hidden = 0;

      uint32_t accepted_main = 0;
      bool rejected = false;
      bool rescued_via_top2 = false;
      int32_t rescued_sibling_row = -1;
      int32_t final_bonus_or_correction_tok = -1;

      const std::vector<float>* cur_target_logits = &root_target_logits;

      for (uint32_t s = 0; s < num_main_steps; ++s) {
        const int32_t m_idx = main_node_idx[s];
        const VerifyTreeNode& m_node = tree_nodes[static_cast<size_t>(m_idx)];
        const int32_t sib_idx = sibling_node_idx[s];

        if (config_.greedy_mode) {
          const HeadScreenResult t_hs =
              head_screen_top2(cur_target_logits->data(), cur_target_logits->size());
          const int32_t target_argmax = t_hs.tok1;

          if (m_node.token_id == target_argmax) {
            // Main path token accepted!
            rescue_plan.copies[rescue_plan.num_copies++] = KvRescueCopyOp{
                m_node.verify_row, base_rope_pos + accepted_main, m_node.rope_pos, m_node.token_id};
            rescue_plan.rescued_hidden_row = m_node.verify_row;
            rescue_plan.has_rescued_hidden = 1;
            ++accepted_main;
            cur_target_logits = &node_target_logits[static_cast<size_t>(m_node.verify_row)];
          } else {
            rejected = true;
            // Check Top-2 Mini-Tree sibling rescue!
            if (sib_idx >= 0 &&
                tree_nodes[static_cast<size_t>(sib_idx)].token_id == target_argmax) {
              const VerifyTreeNode& s_node = tree_nodes[static_cast<size_t>(sib_idx)];
              rescue_plan.copies[rescue_plan.num_copies++] = KvRescueCopyOp{
                  s_node.verify_row, base_rope_pos + accepted_main, s_node.rope_pos,
                  s_node.token_id};
              rescue_plan.rescued_hidden_row = s_node.verify_row;
              rescue_plan.has_rescued_hidden = 1;
              rescue_plan.used_top2_rescue = 1;
              rescued_via_top2 = true;
              rescued_sibling_row = static_cast<int32_t>(s_node.verify_row);
              ++telemetry_.top2_rescues_succeeded;

              // Bonus token directly from rescued sibling's verified target logits!
              const auto& sib_next_logits =
                  node_target_logits[static_cast<size_t>(s_node.verify_row)];
              final_bonus_or_correction_tok =
                  head_screen_top2(sib_next_logits.data(), sib_next_logits.size()).tok1;
            } else {
              final_bonus_or_correction_tok = target_argmax;
            }
            break;
          }
        } else {
          // Exact stochastic rejection sampling (Leviathan + SpecInfer multi-branch).
          softmax_to_double(cur_target_logits->data(), cur_target_logits->size(),
                            config_.temperature, target_p);
          const double p_x1 = target_p[static_cast<size_t>(m_node.token_id)];
          const double q_x1 = m_node.is_one_hot_prop
                                  ? 1.0
                                  : step_q1_probs[s][static_cast<size_t>(m_node.token_id)];
          const double alpha1 = (q_x1 > 0.0) ? std::min(1.0, p_x1 / q_x1) : 0.0;
          const double u1 = rng_.next_uniform01();

          if (u1 < alpha1) {
            // Main path token accepted!
            rescue_plan.copies[rescue_plan.num_copies++] = KvRescueCopyOp{
                m_node.verify_row, base_rope_pos + accepted_main, m_node.rope_pos, m_node.token_id};
            rescue_plan.rescued_hidden_row = m_node.verify_row;
            rescue_plan.has_rescued_hidden = 1;
            ++accepted_main;
            cur_target_logits = &node_target_logits[static_cast<size_t>(m_node.verify_row)];
          } else {
            rejected = true;
            // Compute exact residual distribution p^(1)(x) = max(0, p(x) - q1(x)) / Z1.
            if (m_node.is_one_hot_prop) {
              res1.assign(target_p.size(), 0.0);
              double z1 = 0.0;
              for (size_t v = 0; v < target_p.size(); ++v) {
                const double val =
                    (static_cast<int32_t>(v) == m_node.token_id) ? 0.0 : target_p[v];
                res1[v] = val;
                z1 += val;
              }
              if (z1 > 0.0) {
                const double inv_z1 = 1.0 / z1;
                for (double& x : res1) x *= inv_z1;
              }
            } else {
              (void)compute_residual_distribution(target_p, step_q1_probs[s], res1);
            }

            // Check Top-2 Mini-Tree sibling rescue against residual p^(1)!
            if (sib_idx >= 0) {
              const VerifyTreeNode& s_node = tree_nodes[static_cast<size_t>(sib_idx)];
              const double p1_x2 = res1[static_cast<size_t>(s_node.token_id)];
              const double q2_x2 = step_q2_probs[s][static_cast<size_t>(s_node.token_id)];
              const double alpha2 = (q2_x2 > 0.0) ? std::min(1.0, p1_x2 / q2_x2) : 0.0;
              const double u2 = rng_.next_uniform01();

              if (u2 < alpha2) {
                // Top-2 sibling rescued! Exact marginal distribution preserved.
                rescue_plan.copies[rescue_plan.num_copies++] = KvRescueCopyOp{
                    s_node.verify_row, base_rope_pos + accepted_main, s_node.rope_pos,
                    s_node.token_id};
                rescue_plan.rescued_hidden_row = s_node.verify_row;
                rescue_plan.has_rescued_hidden = 1;
                rescue_plan.used_top2_rescue = 1;
                rescued_via_top2 = true;
                rescued_sibling_row = static_cast<int32_t>(s_node.verify_row);
                ++telemetry_.top2_rescues_succeeded;

                // Bonus token sampled from rescued sibling's verified target logits.
                const auto& sib_next_logits =
                    node_target_logits[static_cast<size_t>(s_node.verify_row)];
                final_bonus_or_correction_tok = select_from_target_logits(sib_next_logits);
              } else {
                // Both rejected -> sample from second exact residual p^(2).
                (void)compute_residual_distribution(res1, step_q2_probs[s], res2);
                final_bonus_or_correction_tok = sample_categorical(res2, rng_);
              }
            } else {
              final_bonus_or_correction_tok = sample_categorical(res1, rng_);
            }
            break;
          }
        }
      }

      // If all drafted main tokens were accepted, emit 1 bonus token from the last node!
      const bool full_accept = (!rejected && accepted_main == num_main_steps && num_main_steps > 0);
      if (full_accept) {
        ++telemetry_.full_accept_rounds;
        final_bonus_or_correction_tok = select_from_target_logits(*cur_target_logits);
      }

      // Populate bonus/correction token metadata if within remaining token budget.
      const bool will_emit_bonus =
          (final_bonus_or_correction_tok >= 0) &&
          (result.emitted_tokens.size() + rescue_plan.num_copies < max_new_tokens);
      if (will_emit_bonus) {
        rescue_plan.has_bonus_token = 1;
        rescue_plan.bonus_token_id = final_bonus_or_correction_tok;
        rescue_plan.bonus_rope_pos = base_rope_pos + rescue_plan.num_copies;
      }

      // Commit KV-slot & hidden-row rescue plan before advancing sequence.
      rescue_plan.final_kv_len =
          base_rope_pos + rescue_plan.num_copies + (will_emit_bonus ? 1U : 0U);
      commit_kv_fn(rescue_plan, tree_nodes.data(), num_nodes);
      result.last_rescue_plan = rescue_plan;

      // Append accepted tokens + optional rescued sibling + bonus/correction token.
      auto emit_token = [&](int32_t tok) {
        if (result.emitted_tokens.size() >= max_new_tokens || result.hit_eos) return;
        sequence.push_back(tok);
        result.emitted_tokens.push_back(tok);
        pending_bg0_tokens.push_back(tok);
        ++telemetry_.total_tokens_emitted;
        if (eos_token >= 0 && tok == eos_token) {
          result.hit_eos = true;
        }
      };

      for (uint32_t i = 0; i < rescue_plan.num_copies; ++i) {
        emit_token(rescue_plan.copies[i].token_id);
      }
      if (final_bonus_or_correction_tok >= 0) {
        emit_token(final_bonus_or_correction_tok);
      }
      (void)rescued_via_top2;
      (void)rescued_sibling_row;

      // Update copy_mode streak for next round.
      if (config_.enable_shadow_ngram) {
        shadow_table_.on_round_result(full_accept, config_.copy_mode_trigger_streak);
      }

      ++telemetry_.rounds_executed;
      // Autonomous loop incurs 0 host roundtrips per round.
    }

    // Flush any remaining committed tokens into ShadowNgramTable on burst exit.
    if (config_.enable_shadow_ngram && !pending_bg0_tokens.empty()) {
      shadow_table_.bg0_ingest_tokens(pending_bg0_tokens.data(), pending_bg0_tokens.size());
      pending_bg0_tokens.clear();
      ++telemetry_.bg0_shadow_updates;
    }

    state_ = SpecLoopState::BURST_COMPLETE;
    result.final_state = state_;
    result.telemetry = telemetry_;
    return result;
  }

 private:
  [[nodiscard]] int32_t select_from_target_logits(const std::vector<float>& logits) {
    if (config_.greedy_mode) {
      return head_screen_top2(logits.data(), logits.size()).tok1;
    }
    std::vector<double> probs;
    softmax_to_double(logits.data(), logits.size(), config_.temperature, probs);
    return sample_categorical(probs, rng_);
  }

  SpecAutonomousConfig config_{};
  SplitMix64Rng rng_{};
  ShadowNgramTable shadow_table_{};
  SpecTelemetry telemetry_{};
  SpecLoopState state_ = SpecLoopState::IDLE;
};

}  // namespace strata::r24::gpu_mcu
