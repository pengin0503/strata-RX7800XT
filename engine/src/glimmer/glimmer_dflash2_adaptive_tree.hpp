#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 9: Entropy-Driven Dynamic DFlash-2 Tree
// Topology Optimizer (Single M=16 RDNA3 WMMA Verify Budget, RX 7800 XT)
//
// Dynamically selects the highest expected-throughput DFlash-2 speculative
// tree topology inside a fixed 16-node WMMA verification budget based on
// smoothed (EMA) draft acceptance rate, draft Shannon entropy, and measured
// AR vs. verify step latencies:
//   - Bypass (k=0, 1 node):        AR-only when E[total_tok] * t_ar <= t_verify
//   - Deep Chain (1x15, depth=15): High-confidence code/boilerplate (acc >= 0.75)
//   - Balanced Bushy ([1,3,6,6]):  Medium-entropy reasoning/JSON (0.35 <= acc < 0.75)
//   - Wide Shallow Fan ([1,5,10]): Uncertain branching (0.20 <= acc < 0.35)
//
// Emits a valid topological parent[16] array directly compatible with
// strata::glimmer::tree_spec::SpecTokenTree and build_tree_attention_mask().
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_dflash2_speculative.hpp"
#include "glimmer_dflash2_specter_cost_model.hpp"
#include "glimmer_mtp_tree_spec.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string_view>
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

namespace strata::glimmer::adaptive_tree {

// ============================================================================
// 1. TreeTopologyPreset & TreeTopologyShape
// ============================================================================
enum class TreeTopologyPreset : uint8_t {
  kBypass = 0,          // AR-only (1 node: root only, k=0 speculative drafts)
  kDeepChain = 1,       // Linear chain 1x15 (16 nodes, depth=15)
  kBalancedBushy = 2,   // Balanced tree [1, 3, 6, 6] (16 nodes, depth=3)
  kWideShallowFan = 3,  // Wide shallow fan [1, 5, 10] (16 nodes, depth=2)
};

[[nodiscard]] constexpr std::string_view preset_name(TreeTopologyPreset p) noexcept {
  switch (p) {
    case TreeTopologyPreset::kBypass:
      return "Bypass(k=0)";
    case TreeTopologyPreset::kDeepChain:
      return "DeepChain(1x15)";
    case TreeTopologyPreset::kBalancedBushy:
      return "BalancedBushy([1,3,6,6])";
    case TreeTopologyPreset::kWideShallowFan:
      return "WideShallowFan([1,5,10])";
  }
  return "Unknown";
}

struct TreeTopologyShape {
  static constexpr uint32_t kMaxWmmaNodes = tree_spec::SpecTokenTree::kMaxNodes;  // 16
  static constexpr uint32_t kBranchLevels = 5U;

  TreeTopologyPreset preset = TreeTopologyPreset::kBypass;
  uint32_t max_nodes = 1U;
  uint32_t max_depth = 0U;
  // Node counts per depth level [0..4]. For DeepChain with max_depth > 4,
  // levels 5..max_depth implicitly carry 1 node each (linear chain extension).
  std::array<uint32_t, kBranchLevels> branching_per_level{1U, 0U, 0U, 0U, 0U};

  [[nodiscard]] constexpr bool is_chain_extension() const noexcept {
    return (max_depth >= kBranchLevels) &&
           (branching_per_level[0] == 1U) &&
           (branching_per_level[1] == 1U) &&
           (branching_per_level[2] == 1U) &&
           (branching_per_level[3] == 1U) &&
           (branching_per_level[4] == 1U);
  }

  [[nodiscard]] constexpr uint32_t total_nodes() const noexcept {
    uint64_t sum = 0ULL;
    for (uint32_t l = 0U; l < kBranchLevels; ++l) {
      sum += static_cast<uint64_t>(branching_per_level[l]);
    }
    if (is_chain_extension()) {
      sum += static_cast<uint64_t>(max_depth - (kBranchLevels - 1U));
    }
    return (sum > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(sum);
  }

  [[nodiscard]] constexpr bool valid() const noexcept {
    if (max_nodes == 0U || max_nodes > kMaxWmmaNodes) return false;
    if (branching_per_level[0] != 1U) return false;
    if (max_depth >= kMaxWmmaNodes) return false;
    for (uint32_t l = 0U; l < kBranchLevels; ++l) {
      if (branching_per_level[l] > kMaxWmmaNodes) return false;
    }

    const uint32_t tot = total_nodes();
    if (tot == 0U || tot > max_nodes || tot > kMaxWmmaNodes) return false;

    if (is_chain_extension()) {
      return tot == (max_depth + 1U);
    }

    bool seen_zero = false;
    uint32_t last_nonzero = 0U;
    for (uint32_t l = 0U; l < kBranchLevels; ++l) {
      const uint32_t c = branching_per_level[l];
      if (c == 0U) {
        seen_zero = true;
      } else {
        if (seen_zero) return false;
        last_nonzero = l;
      }
    }
    return max_depth == last_nonzero;
  }
};

static_assert(TreeTopologyShape::kMaxWmmaNodes == GlimmerConfig::kWmmaM,
              "Adaptive tree budget must match RDNA3 M=16 WMMA tile");

[[nodiscard]] constexpr TreeTopologyShape make_preset_shape(TreeTopologyPreset preset) noexcept {
  switch (preset) {
    case TreeTopologyPreset::kBypass:
      return TreeTopologyShape{
          .preset = TreeTopologyPreset::kBypass,
          .max_nodes = 1U,
          .max_depth = 0U,
          .branching_per_level = {1U, 0U, 0U, 0U, 0U},
      };
    case TreeTopologyPreset::kDeepChain:
      return TreeTopologyShape{
          .preset = TreeTopologyPreset::kDeepChain,
          .max_nodes = 16U,
          .max_depth = 15U,
          .branching_per_level = {1U, 1U, 1U, 1U, 1U},
      };
    case TreeTopologyPreset::kBalancedBushy:
      return TreeTopologyShape{
          .preset = TreeTopologyPreset::kBalancedBushy,
          .max_nodes = 16U,
          .max_depth = 3U,
          .branching_per_level = {1U, 3U, 6U, 6U, 0U},
      };
    case TreeTopologyPreset::kWideShallowFan:
      return TreeTopologyShape{
          .preset = TreeTopologyPreset::kWideShallowFan,
          .max_nodes = 16U,
          .max_depth = 2U,
          .branching_per_level = {1U, 5U, 10U, 0U, 0U},
      };
  }
  return TreeTopologyShape{};
}

// Compile-time validation of all four built-in topology presets.
static_assert(make_preset_shape(TreeTopologyPreset::kBypass).valid());
static_assert(make_preset_shape(TreeTopologyPreset::kBypass).total_nodes() == 1U);
static_assert(make_preset_shape(TreeTopologyPreset::kDeepChain).valid());
static_assert(make_preset_shape(TreeTopologyPreset::kDeepChain).total_nodes() == 16U);
static_assert(make_preset_shape(TreeTopologyPreset::kBalancedBushy).valid());
static_assert(make_preset_shape(TreeTopologyPreset::kBalancedBushy).total_nodes() == 16U);
static_assert(make_preset_shape(TreeTopologyPreset::kWideShallowFan).valid());
static_assert(make_preset_shape(TreeTopologyPreset::kWideShallowFan).total_nodes() == 16U);

// Emits a topologically sorted parent[16] array (parent[0] = -1, unused = -1,
// 0 <= parent[i] < i for all active nodes 1..total_nodes()-1) ready for
// strata::glimmer::tree_spec::SpecTokenTree.
[[nodiscard]] constexpr std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes>
emit_parent_array(const TreeTopologyShape& shape) noexcept {
  std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes> parent{};
  parent.fill(tree_spec::SpecTokenTree::kNoParent);
  if (!shape.valid()) {
    return parent;
  }

  const uint32_t total = shape.total_nodes();
  parent[0] = tree_spec::SpecTokenTree::kNoParent;
  if (total == 1U) {
    return parent;
  }

  if (shape.is_chain_extension()) {
    for (uint32_t i = 1U; i < total; ++i) {
      parent[i] = static_cast<int32_t>(i - 1U);
    }
    return parent;
  }

  uint32_t prev_start = 0U;
  uint32_t prev_count = 1U;
  uint32_t cursor = 1U;

  for (uint32_t l = 1U; l < TreeTopologyShape::kBranchLevels; ++l) {
    const uint32_t level_count = shape.branching_per_level[l];
    if (level_count == 0U || prev_count == 0U) break;

    const uint32_t level_start = cursor;
    for (uint32_t j = 0U; j < level_count && cursor < total; ++j) {
      // Evenly distribute children across parents at the previous level.
      const uint32_t p_idx = prev_start + ((j * prev_count) / level_count);
      parent[cursor++] = static_cast<int32_t>(p_idx);
    }
    prev_start = level_start;
    prev_count = cursor - level_start;
  }

  return parent;
}

[[nodiscard]] constexpr std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes>
emit_parent_array(TreeTopologyPreset preset) noexcept {
  return emit_parent_array(make_preset_shape(preset));
}

// Helper: validates any parent[16] array for SpecTokenTree compatibility.
[[nodiscard]] constexpr bool validate_parent_array(
    const std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes>& parent,
    uint32_t node_count) noexcept {
  if (node_count == 0U || node_count > TreeTopologyShape::kMaxWmmaNodes) return false;
  if (parent[0] != tree_spec::SpecTokenTree::kNoParent) return false;
  for (uint32_t i = 1U; i < node_count; ++i) {
    if (parent[i] < 0 || static_cast<uint32_t>(parent[i]) >= i) {
      return false;
    }
  }
  for (uint32_t i = node_count; i < TreeTopologyShape::kMaxWmmaNodes; ++i) {
    if (parent[i] != tree_spec::SpecTokenTree::kNoParent) {
      return false;
    }
  }
  return true;
}

// Wave s11p74: ancestor-closed tree pruning wrapping ext_wave3::trim_ancestor_closed.
// Always preserves root 0 and remaps parent indices into a compact topological parent[16].
[[nodiscard]] inline uint32_t prune_parent_array_ancestor_closed(
    std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes>& parent,
    uint32_t node_count,
    std::span<const float> node_scores,
    uint32_t max_keep) noexcept {
  const uint32_t n = std::min<uint32_t>(node_count, TreeTopologyShape::kMaxWmmaNodes);
  if (n <= 1U || max_keep <= 1U) {
    parent.fill(tree_spec::SpecTokenTree::kNoParent);
    return n > 0U ? 1U : 0U;
  }
  const uint32_t k = std::min<uint32_t>(max_keep, n);
  std::vector<int32_t> pvec(parent.begin(), parent.begin() + static_cast<std::ptrdiff_t>(n));
  // Select top-k nodes by score (always including root 0) to form keep_mask, then close ancestors.
  std::vector<uint32_t> order(n);
  for (uint32_t i = 0U; i < n; ++i) order[i] = i;
  std::stable_sort(order.begin() + 1, order.end(), [&](uint32_t a, uint32_t b) {
    const float sa = (a < node_scores.size() && std::isfinite(node_scores[a])) ? node_scores[a] : 0.0f;
    const float sb = (b < node_scores.size() && std::isfinite(node_scores[b])) ? node_scores[b] : 0.0f;
    return sa > sb;
  });
  std::vector<uint8_t> keep_mask(n, 0U);
  keep_mask[0] = 1U;
  for (uint32_t idx = 1U; idx < k; ++idx) {
    int32_t cur = static_cast<int32_t>(order[idx]);
    while (cur >= 0 && static_cast<uint32_t>(cur) < n && keep_mask[static_cast<size_t>(cur)] == 0U) {
      keep_mask[static_cast<size_t>(cur)] = 1U;
      cur = pvec[static_cast<size_t>(cur)];
    }
  }
  const auto kept = ::strata::gfx1101::ext_wave3::trim_ancestor_closed(pvec, keep_mask, k);
  std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes> remap{};
  remap.fill(tree_spec::SpecTokenTree::kNoParent);
  std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes> out{};
  out.fill(tree_spec::SpecTokenTree::kNoParent);
  uint32_t out_n = 0U;
  for (int32_t old_idx : kept) {
    if (old_idx < 0 || static_cast<uint32_t>(old_idx) >= n) continue;
    if (out_n >= TreeTopologyShape::kMaxWmmaNodes) break;
    remap[static_cast<size_t>(old_idx)] = static_cast<int32_t>(out_n);
    const int32_t old_p = parent[static_cast<size_t>(old_idx)];
    out[out_n] = (old_p >= 0 && static_cast<uint32_t>(old_p) < n)
                     ? remap[static_cast<size_t>(old_p)]
                     : tree_spec::SpecTokenTree::kNoParent;
    ++out_n;
  }
  if (out_n == 0U) {
    out[0] = tree_spec::SpecTokenTree::kNoParent;
    out_n = 1U;
  }
  parent = out;
  return out_n;
}

// Helper: constructs a SpecTokenTree directly from a preset and draft tokens.
[[nodiscard]] inline tree_spec::SpecTokenTree build_spec_tree_from_preset(
    TreeTopologyPreset preset,
    uint32_t root_token,
    std::span<const uint32_t> draft_tokens = {},
    std::span<const float> step_probs = {}) noexcept {
  const TreeTopologyShape shape = make_preset_shape(preset);
  const auto parent = emit_parent_array(shape);
  const uint32_t total = shape.total_nodes();

  tree_spec::SpecTokenTree tree{};
  tree.init_root(root_token);

  for (uint32_t i = 1U; i < total; ++i) {
    const uint32_t tok = ((i - 1U) < draft_tokens.size()) ? draft_tokens[i - 1U] : i;
    const float p = ((i - 1U) < step_probs.size()) ? step_probs[i - 1U] : 0.5f;
    (void)tree.add_child(parent[i], tok, p, total);
  }
  return tree;
}

// ============================================================================
// 2. AdaptiveTreeTopologyController
// ============================================================================
struct AdaptiveControllerConfig {
  float ema_alpha_accept = 0.25f;
  float ema_alpha_entropy = 0.25f;
  float initial_accept_rate = 0.55f;
  float initial_entropy = 1.50f;
  // Acceptance-rate regime boundaries
  float deep_chain_accept_threshold = 0.75f;
  float balanced_accept_threshold = 0.35f;
  float wide_fan_accept_threshold = 0.20f;
  // Hysteresis controls to prevent topology thrashing
  uint32_t hysteresis_steps = 3U;
  float switch_throughput_margin = 0.01f;  // Require >= 1% expected gain to switch
  // Entropy upper bound (nats) for sanitization
  float max_entropy_nats = 12.0f;
  // Bypass reacts immediately when verify is slower than AR (zero prose regression)
  bool fast_bypass = true;
  // Wave s11p53: opt-in Specter Cost-Model K* depth controller (default OFF)
  bool enable_specter_cost_model = specter_cost::kDefaultEnableSpecterCostModel;
  int32_t specter_max_depth = specter_cost::kMaxDraftDepth;
  // Wave s11p74: default-ON IRLS online slope telemetry & ancestor-closed trim
  bool enable_tree_irls_bank = true;
  bool enable_ancestor_closed_trim = true;
};

struct TopologyDecision {
  TreeTopologyPreset selected = TreeTopologyPreset::kBalancedBushy;
  TreeTopologyPreset candidate = TreeTopologyPreset::kBalancedBushy;
  TreeTopologyShape shape{};
  std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes> parent{};
  float ema_accept_rate = 0.0f;
  float ema_entropy = 0.0f;
  float expected_accepted_drafts = 0.0f;
  float expected_tokens_per_step = 1.0f;
  float expected_ar_tps = 0.0f;
  float expected_selected_tps = 0.0f;
  bool bypassed = false;
  bool switched = false;
  int32_t specter_recommended_depth = 0;
};

class AdaptiveTreeTopologyController {
 public:
  explicit AdaptiveTreeTopologyController(
      const AdaptiveControllerConfig& cfg = AdaptiveControllerConfig{}) noexcept
      : cfg_(sanitize_config(cfg)),
        ema_accept_(cfg_.initial_accept_rate),
        ema_entropy_(cfg_.initial_entropy),
        current_preset_(TreeTopologyPreset::kBalancedBushy),
        pending_preset_(TreeTopologyPreset::kBalancedBushy) {}

  [[nodiscard]] const AdaptiveControllerConfig& config() const noexcept { return cfg_; }
  [[nodiscard]] float ema_accept_rate() const noexcept { return ema_accept_; }
  [[nodiscard]] float ema_entropy() const noexcept { return ema_entropy_; }
  [[nodiscard]] TreeTopologyPreset current_preset() const noexcept { return current_preset_; }
  [[nodiscard]] uint64_t update_count() const noexcept { return update_count_; }
  [[nodiscard]] uint64_t switch_count() const noexcept { return switch_count_; }

  void reset() noexcept {
    ema_accept_ = cfg_.initial_accept_rate;
    ema_entropy_ = cfg_.initial_entropy;
    current_preset_ = TreeTopologyPreset::kBalancedBushy;
    pending_preset_ = TreeTopologyPreset::kBalancedBushy;
    pending_streak_ = 0U;
    update_count_ = 0U;
    switch_count_ = 0U;
    has_accept_sample_ = false;
    has_entropy_sample_ = false;
    specter_model_ = specter_cost::SpecterCostModel{};
  }

  void update_specter_cost(int32_t drafted, int32_t accepted, float draft_ms, float verify_ms,
                           float cur_hit_rate, bool used_suffix = false,
                           bool flushed_pending = false) noexcept {
    if (!cfg_.enable_specter_cost_model) return;
    specter_model_.update(drafted, accepted, draft_ms, verify_ms, cur_hit_rate,
                          used_suffix, flushed_pending);
  }

  [[nodiscard]] int32_t choose_specter_depth(bool suffix_mode = false) noexcept {
    if (!cfg_.enable_specter_cost_model) return 0;
    return specter_model_.choose_depth(cfg_.specter_max_depth, suffix_mode);
  }

  [[nodiscard]] const specter_cost::SpecterCostModel& specter_cost_model() const noexcept {
    return specter_model_;
  }

  // Computes Shannon entropy H = -sum(p_i * log(p_i)) in nats, sanitizing NaN/Inf/negatives.
  [[nodiscard]] static float compute_shannon_entropy(std::span<const float> probs) noexcept {
    if (probs.empty()) return 0.0f;
    double sum = 0.0;
    for (float p : probs) {
      if (std::isfinite(p) && p > 0.0f) {
        sum += static_cast<double>(p);
      }
    }
    if (!(sum > 0.0)) return 0.0f;

    double h = 0.0;
    for (float p : probs) {
      if (std::isfinite(p) && p > 0.0f) {
        const double pn = static_cast<double>(p) / sum;
        h -= pn * std::log(pn);
      }
    }
    if (!std::isfinite(h) || h < 0.0) return 0.0f;
    return static_cast<float>(h);
  }

  // Updates EMA draft acceptance rate directly from a ratio in [0, 1].
  void update_acceptance_rate(float sample_rate) noexcept {
    if (!std::isfinite(sample_rate)) return;
    const float clamped = std::clamp(sample_rate, 0.0f, 1.0f);
    if (!has_accept_sample_) {
      ema_accept_ = clamped;
      has_accept_sample_ = true;
    } else {
      ema_accept_ = cfg_.ema_alpha_accept * clamped +
                    (1.0f - cfg_.ema_alpha_accept) * ema_accept_;
    }
    ema_accept_ = std::clamp(ema_accept_, 0.0f, 1.0f);
    if (cfg_.enable_tree_irls_bank) {
      irls_bank_.update_sample(ema_accept_, clamped, 1.0f);
    }
    ++update_count_;
  }

  [[nodiscard]] const ::strata::gfx1101::ext_wave3::TreeIrlsBank& irls_bank() const noexcept {
    return irls_bank_;
  }

  // Updates EMA acceptance rate from accepted vs drafted token counts.
  void update_acceptance(uint32_t accepted_drafts, uint32_t drafted_tokens) noexcept {
    if (drafted_tokens == 0U) return;
    const float ratio = static_cast<float>(std::min(accepted_drafts, drafted_tokens)) /
                        static_cast<float>(drafted_tokens);
    update_acceptance_rate(ratio);
  }

  // Updates EMA draft Shannon entropy (nats), ignoring NaN/Inf.
  void update_entropy(float entropy_nats) noexcept {
    if (!std::isfinite(entropy_nats)) return;
    const float clamped = std::clamp(entropy_nats, 0.0f, cfg_.max_entropy_nats);
    if (!has_entropy_sample_) {
      ema_entropy_ = clamped;
      has_entropy_sample_ = true;
    } else {
      ema_entropy_ = cfg_.ema_alpha_entropy * clamped +
                     (1.0f - cfg_.ema_alpha_entropy) * ema_entropy_;
    }
    ema_entropy_ = std::clamp(ema_entropy_, 0.0f, cfg_.max_entropy_nats);
  }

  // Estimates expected accepted draft tokens (excluding the free bonus/root token)
  // for a given topology preset under acceptance rate `accept_rate` and draft entropy.
  [[nodiscard]] static float estimate_expected_accepted_drafts(
      TreeTopologyPreset preset,
      float accept_rate,
      float entropy_nats) noexcept {
    const float p = std::isfinite(accept_rate) ? std::clamp(accept_rate, 0.0f, 1.0f) : 0.0f;
    const float h = std::isfinite(entropy_nats) ? std::clamp(entropy_nats, 0.0f, 12.0f) : 0.0f;

    // Normalized entropy factor in [0, 1] describing how much mass sits outside top-1.
    const float spread = std::clamp(h / 4.0f, 0.0f, 1.0f);

    // Branch coverage gain: probability that a target token is covered when width is `w`.
    // Scales with both draft confidence (p) and remaining mass so high-entropy prose
    // (low p, high H) correctly triggers Bypass instead of over-crediting extra branches.
    auto branch_prob = [&](uint32_t width) noexcept -> float {
      if (width <= 1U) return p;
      const float miss = 1.0f - p;
      const float conf_scale = std::clamp(p * 1.4f, 0.0f, 1.0f);
      const float entropy_damp = 1.0f - 0.35f * spread;
      // Wave s11p34: constexpr LUT avoids std::pow in per-step tree topology scoring.
      static constexpr std::array<float, 16> kPow072 = {
          1.0f, 0.72f, 0.5184f, 0.373248f, 0.26873856f, 0.19349176f,
          0.13931407f, 0.10030613f, 0.07222041f, 0.05199870f, 0.03743906f,
          0.02695612f, 0.01940841f, 0.01397405f, 0.01006132f, 0.00724415f};
      const uint32_t exp_idx = width - 1U;
      const float p072 = (exp_idx < kPow072.size())
                             ? kPow072[exp_idx]
                             : std::pow(0.72f, static_cast<float>(exp_idx));
      const float width_gain = 1.0f - p072;
      const float extra_capture = conf_scale * entropy_damp * 0.75f * width_gain;
      return std::clamp(p + miss * extra_capture, p, std::max(p, 0.99f));
    };

    switch (preset) {
      case TreeTopologyPreset::kBypass:
        return 0.0f;

      case TreeTopologyPreset::kDeepChain: {
        // 1x15 linear chain: geometric survival along depth 1..15.
        float expected = 0.0f;
        float surv = 1.0f;
        for (uint32_t d = 1U; d <= 15U; ++d) {
          surv *= p;
          expected += surv;
        }
        return expected;
      }

      case TreeTopologyPreset::kBalancedBushy: {
        // [1, 3, 6, 6] => branching factors per level: (3, 2, 1).
        const float p1 = branch_prob(3U);
        const float p2 = branch_prob(2U);
        const float p3 = branch_prob(1U);
        return p1 + (p1 * p2) + (p1 * p2 * p3);
      }

      case TreeTopologyPreset::kWideShallowFan: {
        // [1, 5, 10] => branching factors per level: (5, 2).
        const float p1 = branch_prob(5U);
        const float p2 = branch_prob(2U);
        return p1 + (p1 * p2);
      }
    }
    return 0.0f;
  }

  // Chooses the optimal topology preset given instantaneous draft entropy and
  // measured AR vs. WMMA verify latencies (ms), applying hysteresis to prevent thrashing.
  [[nodiscard]] TopologyDecision evaluate(float entropy_nats,
                                          float t_ar_ms,
                                          float t_verify_ms) noexcept {
    if (std::isfinite(entropy_nats)) {
      update_entropy(entropy_nats);
    }

    const float ar_ms = (std::isfinite(t_ar_ms) && t_ar_ms > 0.0f) ? std::max(t_ar_ms, 1.0e-6f) : 1.0f;
    const float ver_ms = (std::isfinite(t_verify_ms) && t_verify_ms > 0.0f)
                             ? std::max(t_verify_ms, 1.0e-6f)
                             : ar_ms;
    const float ar_tps = 1.0f / ar_ms;

    // 1. Evaluate expected accepted drafts & throughput for all speculative presets.
    constexpr std::array<TreeTopologyPreset, 3> kSpecPresets = {
        TreeTopologyPreset::kDeepChain,
        TreeTopologyPreset::kBalancedBushy,
        TreeTopologyPreset::kWideShallowFan,
    };

    TreeTopologyPreset best_spec = TreeTopologyPreset::kBalancedBushy;
    float best_drafts = -1.0f;
    for (TreeTopologyPreset preset : kSpecPresets) {
      const float d = estimate_expected_accepted_drafts(preset, ema_accept_, ema_entropy_);
      if (d > best_drafts) {
        best_drafts = d;
        best_spec = preset;
      }
    }

    // Apply explicit regime guidance for stability at the stated acceptance boundaries.
    TreeTopologyPreset regime_preset = best_spec;
    if (ema_accept_ >= cfg_.deep_chain_accept_threshold) {
      regime_preset = TreeTopologyPreset::kDeepChain;
    } else if (ema_accept_ >= cfg_.balanced_accept_threshold) {
      regime_preset = TreeTopologyPreset::kBalancedBushy;
    } else if (ema_accept_ >= cfg_.wide_fan_accept_threshold) {
      regime_preset = TreeTopologyPreset::kWideShallowFan;
    }

    const float regime_drafts =
        estimate_expected_accepted_drafts(regime_preset, ema_accept_, ema_entropy_);
    const float candidate_drafts = (regime_drafts >= best_drafts * 0.90f) ? regime_drafts : best_drafts;
    TreeTopologyPreset candidate = (regime_drafts >= best_drafts * 0.90f) ? regime_preset : best_spec;

    // 2. Bypass condition: E[total_tokens] * t_ar <= t_verify.
    //    Since total emitted tokens per verify step = 1 (bonus) + E[accepted_drafts],
    //    verify throughput (total / t_verify) <= AR throughput (1 / t_ar)
    //    iff total * t_ar <= t_verify.
    const float total_tokens = 1.0f + best_drafts;
    const bool should_bypass = (total_tokens * ar_ms) <= ver_ms;
    if (should_bypass) {
      candidate = TreeTopologyPreset::kBypass;
    }

    // 3. Apply hysteresis before committing a preset transition.
    bool switched = false;
    if (candidate == current_preset_) {
      pending_preset_ = candidate;
      pending_streak_ = 0U;
    } else {
      const float cur_drafts =
          estimate_expected_accepted_drafts(current_preset_, ema_accept_, ema_entropy_);
      const float cur_tps =
          (current_preset_ == TreeTopologyPreset::kBypass) ? ar_tps : ((1.0f + cur_drafts) / ver_ms);
      const float cand_tps =
          (candidate == TreeTopologyPreset::kBypass) ? ar_tps : ((1.0f + candidate_drafts) / ver_ms);

      const bool immediate_bypass = cfg_.fast_bypass && (candidate == TreeTopologyPreset::kBypass);
      const bool beats_margin = cand_tps >= cur_tps * (1.0f + cfg_.switch_throughput_margin);

      if (immediate_bypass) {
        current_preset_ = candidate;
        pending_preset_ = candidate;
        pending_streak_ = 0U;
        switched = true;
        ++switch_count_;
      } else if (beats_margin || cur_tps <= 0.0f || should_bypass) {
        if (candidate == pending_preset_) {
          ++pending_streak_;
        } else {
          pending_preset_ = candidate;
          pending_streak_ = 1U;
        }
        if (pending_streak_ >= cfg_.hysteresis_steps) {
          current_preset_ = candidate;
          pending_streak_ = 0U;
          switched = true;
          ++switch_count_;
        }
      } else {
        pending_preset_ = current_preset_;
        pending_streak_ = 0U;
      }
    }

    const float sel_drafts =
        estimate_expected_accepted_drafts(current_preset_, ema_accept_, ema_entropy_);
    const float sel_total = 1.0f + sel_drafts;
    const float sel_tps =
        (current_preset_ == TreeTopologyPreset::kBypass) ? ar_tps : (sel_total / ver_ms);

    const TreeTopologyShape shape = make_preset_shape(current_preset_);
    return TopologyDecision{
        .selected = current_preset_,
        .candidate = candidate,
        .shape = shape,
        .parent = adaptive_tree::emit_parent_array(shape),
        .ema_accept_rate = ema_accept_,
        .ema_entropy = ema_entropy_,
        .expected_accepted_drafts = sel_drafts,
        .expected_tokens_per_step = sel_total,
        .expected_ar_tps = ar_tps,
        .expected_selected_tps = sel_tps,
        .bypassed = (current_preset_ == TreeTopologyPreset::kBypass),
        .switched = switched,
        .specter_recommended_depth =
            cfg_.enable_specter_cost_model
                ? specter_model_.choose_depth(cfg_.specter_max_depth, false)
                : 0,
    };
  }

  // Convenience overload returning just the selected topology preset.
  [[nodiscard]] TreeTopologyPreset select_topology(float entropy_nats,
                                                   float t_ar_ms,
                                                   float t_verify_ms) noexcept {
    return evaluate(entropy_nats, t_ar_ms, t_verify_ms).selected;
  }

  [[nodiscard]] std::array<int32_t, TreeTopologyShape::kMaxWmmaNodes>
  emit_parent_array() const noexcept {
    return adaptive_tree::emit_parent_array(current_preset_);
  }

 private:
  [[nodiscard]] static AdaptiveControllerConfig sanitize_config(
      AdaptiveControllerConfig cfg) noexcept {
    if (!std::isfinite(cfg.ema_alpha_accept)) cfg.ema_alpha_accept = 0.25f;
    cfg.ema_alpha_accept = std::clamp(cfg.ema_alpha_accept, 0.01f, 1.0f);

    if (!std::isfinite(cfg.ema_alpha_entropy)) cfg.ema_alpha_entropy = 0.25f;
    cfg.ema_alpha_entropy = std::clamp(cfg.ema_alpha_entropy, 0.01f, 1.0f);

    if (!std::isfinite(cfg.initial_accept_rate)) cfg.initial_accept_rate = 0.55f;
    cfg.initial_accept_rate = std::clamp(cfg.initial_accept_rate, 0.0f, 1.0f);

    if (!std::isfinite(cfg.max_entropy_nats) || cfg.max_entropy_nats <= 0.0f) {
      cfg.max_entropy_nats = 12.0f;
    }
    if (!std::isfinite(cfg.initial_entropy)) cfg.initial_entropy = 1.50f;
    cfg.initial_entropy = std::clamp(cfg.initial_entropy, 0.0f, cfg.max_entropy_nats);

    if (!std::isfinite(cfg.deep_chain_accept_threshold)) cfg.deep_chain_accept_threshold = 0.75f;
    if (!std::isfinite(cfg.balanced_accept_threshold)) cfg.balanced_accept_threshold = 0.35f;
    if (!std::isfinite(cfg.wide_fan_accept_threshold)) cfg.wide_fan_accept_threshold = 0.20f;
    cfg.wide_fan_accept_threshold = std::clamp(cfg.wide_fan_accept_threshold, 0.0f, 1.0f);
    cfg.balanced_accept_threshold =
        std::clamp(cfg.balanced_accept_threshold, cfg.wide_fan_accept_threshold, 1.0f);
    cfg.deep_chain_accept_threshold =
        std::clamp(cfg.deep_chain_accept_threshold, cfg.balanced_accept_threshold, 1.0f);
    if (!std::isfinite(cfg.switch_throughput_margin)) cfg.switch_throughput_margin = 0.01f;
    cfg.switch_throughput_margin = std::clamp(cfg.switch_throughput_margin, 0.0f, 0.5f);
    cfg.hysteresis_steps = std::max<uint32_t>(cfg.hysteresis_steps, 1U);
    cfg.specter_max_depth = std::clamp(cfg.specter_max_depth, 1, specter_cost::kMaxDraftDepth);
    return cfg;
  }

  AdaptiveControllerConfig cfg_{};
  float ema_accept_ = 0.55f;
  float ema_entropy_ = 1.50f;
  TreeTopologyPreset current_preset_ = TreeTopologyPreset::kBalancedBushy;
  TreeTopologyPreset pending_preset_ = TreeTopologyPreset::kBalancedBushy;
  uint32_t pending_streak_ = 0U;
  uint64_t update_count_ = 0U;
  uint64_t switch_count_ = 0U;
  bool has_accept_sample_ = false;
  bool has_entropy_sample_ = false;
  specter_cost::SpecterCostModel specter_model_{};
  ::strata::gfx1101::ext_wave3::TreeIrlsBank irls_bank_{};
};

}  // namespace strata::glimmer::adaptive_tree
