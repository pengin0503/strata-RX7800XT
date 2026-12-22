#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Phase 7: EAGLE-2 / Medusa Confidence-Pruned
// Tree Speculative Verification on top of DFlash-2 (Single M=16 WMMA Pass)
//
// Fits strictly within one RDNA3 (RX 7800 XT, gfx1101) M=16x16x16 WMMA verify
// batch with zero extra VRAM bandwidth vs. linear DFlash-2 M=16 verification:
//   - SpecTokenTree: max 16 nodes (root + up to 15 speculative tokens)
//   - expand_confident_tree: greedy top-K confidence-pruned best-first expansion
//   - build_tree_attention_mask: exact 16x16 uint16_t ancestor bitmask (no
//     sibling leakage!) + RoPE/NoPE position_offsets[16]
//   - verify_tree_lossless: greedy exact-match, stochastic exact tree match
//     (optimal 0-KLD for deterministic confidence-pruned trees), and classic
//     SpecInfer residual rejection sampling
//   - compact_accepted_kv_indices: scatter-copy plan moving only accepted tree
//     nodes into contiguous committed KV cache slots
// ============================================================================

#include "glimmer_config.hpp"
#include "glimmer_dflash2_speculative.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace strata::glimmer::tree_spec {

// ============================================================================
// 1. SpecTokenTree (Max 16 nodes matching RDNA3 WMMA M=16 / DFlash2 kBlockSize)
// ============================================================================
struct SpecTokenTree {
  static constexpr uint32_t kMaxNodes = DFlash2Config::kBlockSize;  // 16
  static constexpr int32_t kNoParent = -1;

  std::array<uint32_t, kMaxNodes> token_ids{};
  std::array<int32_t, kMaxNodes> parent{};
  std::array<uint32_t, kMaxNodes> depth{};
  std::array<float, kMaxNodes> node_prob{};      // Conditional step prob P(tok | parent)
  std::array<float, kMaxNodes> cum_log_prob{};   // Sum of log(P) from root to node
  std::array<dflash2::DraftCandidateDist, kMaxNodes> proposal_dists{};  // Per-node draft dist Q
  std::array<bool, kMaxNodes> has_proposal_dist{};
  uint32_t node_count = 0U;
  uint32_t max_depth = 0U;

  constexpr SpecTokenTree() noexcept {
    parent.fill(kNoParent);
    node_prob.fill(0.0f);
    cum_log_prob.fill(-std::numeric_limits<float>::infinity());
  }

  void clear() noexcept {
    token_ids.fill(0U);
    parent.fill(kNoParent);
    depth.fill(0U);
    node_prob.fill(0.0f);
    cum_log_prob.fill(-std::numeric_limits<float>::infinity());
    has_proposal_dist.fill(false);
    node_count = 0U;
    max_depth = 0U;
  }

  // Initializes node 0 as the committed anchor/root token (depth 0, cum_log_prob 0.0).
  void init_root(uint32_t root_token) noexcept {
    clear();
    token_ids[0] = root_token;
    parent[0] = kNoParent;
    depth[0] = 0U;
    node_prob[0] = 1.0f;
    cum_log_prob[0] = 0.0f;
    node_count = 1U;
    max_depth = 0U;
  }

  // Adds a child node under `parent_idx`. Returns new node index, or -1 if full/invalid.
  [[nodiscard]] int32_t add_child(int32_t parent_idx,
                                  uint32_t tok,
                                  float step_prob,
                                  uint32_t node_limit = kMaxNodes) noexcept {
    const uint32_t eff_limit = std::min<uint32_t>(node_limit, kMaxNodes);
    if (node_count == 0U || node_count >= eff_limit) return -1;
    if (parent_idx < 0 || static_cast<uint32_t>(parent_idx) >= node_count) return -1;

    const float clamped_p = (std::isfinite(step_prob) && step_prob > 0.0f)
                                ? std::clamp(step_prob, 1e-12f, 1.0f)
                                : 1e-12f;
    const uint32_t idx = node_count++;
    const auto p_idx = static_cast<uint32_t>(parent_idx);
    token_ids[idx] = tok;
    parent[idx] = parent_idx;
    depth[idx] = depth[p_idx] + 1U;
    node_prob[idx] = clamped_p;
    cum_log_prob[idx] = cum_log_prob[p_idx] + std::log(clamped_p);
    has_proposal_dist[idx] = false;
    if (depth[idx] > max_depth) {
      max_depth = depth[idx];
    }
    return static_cast<int32_t>(idx);
  }

  void set_proposal_dist(uint32_t node_idx, const dflash2::DraftCandidateDist& dist) noexcept {
    if (node_idx < node_count) {
      proposal_dists[node_idx] = dist;
      has_proposal_dist[node_idx] = true;
    }
  }

  // Returns true iff `ancestor` lies on the path from root to `node` (inclusive).
  [[nodiscard]] constexpr bool is_ancestor(uint32_t ancestor, uint32_t node) const noexcept {
    if (ancestor >= node_count || node >= node_count) return false;
    int32_t cur = static_cast<int32_t>(node);
    uint32_t steps = 0U;
    while (cur >= 0 && steps < kMaxNodes) {
      if (static_cast<uint32_t>(cur) == ancestor) return true;
      cur = parent[static_cast<size_t>(cur)];
      ++steps;
    }
    return false;
  }

  // Returns the number of direct children of `node_idx`.
  [[nodiscard]] uint32_t collect_children(
      uint32_t node_idx,
      std::array<uint32_t, kMaxNodes>& out_children) const noexcept {
    uint32_t cnt = 0U;
    if (node_idx >= node_count) return 0U;
    for (uint32_t i = 0U; i < node_count; ++i) {
      if (parent[i] == static_cast<int32_t>(node_idx)) {
        out_children[cnt++] = i;
      }
    }
    return cnt;
  }

  // Writes the root-to-`leaf_idx` node indices in chronological order. Returns path length.
  [[nodiscard]] uint32_t collect_path(
      uint32_t leaf_idx,
      std::array<uint32_t, kMaxNodes>& out_nodes) const noexcept {
    if (leaf_idx >= node_count) return 0U;
    std::array<uint32_t, kMaxNodes> rev{};
    uint32_t len = 0U;
    int32_t cur = static_cast<int32_t>(leaf_idx);
    while (cur >= 0 && len < kMaxNodes) {
      rev[len++] = static_cast<uint32_t>(cur);
      cur = parent[static_cast<size_t>(cur)];
    }
    for (uint32_t i = 0U; i < len; ++i) {
      out_nodes[i] = rev[len - 1U - i];
    }
    return len;
  }
};

static_assert(SpecTokenTree::kMaxNodes == GlimmerConfig::kWmmaM,
              "SpecTokenTree must fit inside a single RDNA3 M=16 WMMA verify tile");
static_assert(SpecTokenTree::kMaxNodes <= 16U,
              "uint16_t row_mask requires at most 16 tree nodes");

// ============================================================================
// Confidence-Pruned Tree Expansion (EAGLE-2 / Medusa style, max_nodes <= 16)
// ============================================================================
struct TreeExpandConfig {
  uint32_t max_nodes = SpecTokenTree::kMaxNodes;  // Hard-capped to 16
  uint32_t max_depth = 7U;                        // Depth 0 = root; max speculative depth
  uint32_t branch_top_k = 4U;                     // Max children expanded per frontier node
  float min_step_prob = 0.05f;                    // Prune weak individual candidates
  float min_cum_prob = 0.01f;                     // Prune weak cumulative branches
};

namespace detail {

struct CandidateEdge {
  int32_t parent_idx = -1;
  uint32_t token_id = 0U;
  float step_prob = 0.0f;
  float cum_log_prob = -std::numeric_limits<float>::infinity();
};

struct StackFrontier {
  static constexpr uint32_t kCap = SpecTokenTree::kMaxNodes * DFlash2Config::kSelectorTopK;
  std::array<CandidateEdge, kCap> data{};
  uint32_t size = 0U;
  void push_back(const CandidateEdge& e) noexcept {
    if (size < kCap) data[size++] = e;
  }
  bool empty() const noexcept { return size == 0U; }
  void erase_at(uint32_t idx) noexcept {
    if (idx + 1U < size) data[idx] = data[size - 1U];
    if (size > 0U) --size;
  }
};

inline void collect_top_edges_for_node(
    int32_t parent_idx,
    float parent_cum_log_prob,
    const dflash2::DraftCandidateDist& dist,
    const TreeExpandConfig& cfg,
    StackFrontier& out_edges) noexcept {
  const uint32_t lim = std::min<uint32_t>(dist.count, DFlash2Config::kSelectorTopK);
  const float safe_min_cum =
      (std::isfinite(cfg.min_cum_prob) && cfg.min_cum_prob > 0.0f) ? cfg.min_cum_prob : 0.0f;
  const float safe_min_step =
      (std::isfinite(cfg.min_step_prob) && cfg.min_step_prob > 0.0f) ? cfg.min_step_prob : 0.0f;
  const float log_min_cum =
      (safe_min_cum > 0.0f) ? std::log(safe_min_cum)
                            : -std::numeric_limits<float>::infinity();

  std::array<std::pair<float, uint32_t>, DFlash2Config::kSelectorTopK> sorted{};
  uint32_t valid_count = 0U;
  for (uint32_t i = 0U; i < lim; ++i) {
    const float p = dist.probs[i];
    if (!std::isfinite(p) || p <= 0.0f) continue;
    // Deduplicate identical token IDs within the same node distribution (keep highest prob).
    bool dup = false;
    for (uint32_t j = 0U; j < valid_count; ++j) {
      if (sorted[j].second == dist.token_ids[i]) {
        const float p_clamped = std::clamp(p, 0.0f, 1.0f);
        if (p_clamped > sorted[j].first) sorted[j].first = p_clamped;
        dup = true;
        break;
      }
    }
    if (!dup) {
      sorted[valid_count++] = {std::clamp(p, 0.0f, 1.0f), dist.token_ids[i]};
    }
  }

  std::sort(sorted.begin(), sorted.begin() + static_cast<std::ptrdiff_t>(valid_count),
            [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });

  const uint32_t take = std::min<uint32_t>(valid_count, cfg.branch_top_k);
  for (uint32_t i = 0U; i < take; ++i) {
    const float p = sorted[i].first;
    if (p < safe_min_step) continue;
    const float cum_lp = parent_cum_log_prob + std::log(std::max(p, 1e-12f));
    if (cum_lp < log_min_cum) continue;
    out_edges.push_back(CandidateEdge{
        .parent_idx = parent_idx,
        .token_id = sorted[i].second,
        .step_prob = p,
        .cum_log_prob = cum_lp,
    });
  }
}

[[nodiscard]] inline uint32_t safe_argmax_probs(std::span<const float> row) noexcept {
  if (row.empty()) return 0U;
  return strata::common::argmax_logits(row.data(), row.size());
}

[[nodiscard]] inline uint32_t sample_categorical_safe(std::span<const float> probs,
                                                      float u01) noexcept {
  if (probs.empty()) return 0U;
  double total = 0.0;
  uint32_t last_pos = 0U;
  for (uint32_t v = 0U; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      total += static_cast<double>(p);
      last_pos = v;
    }
  }
  if (total <= 0.0) return safe_argmax_probs(probs);
  double r = static_cast<double>(std::clamp(u01, 0.0f, 1.0f)) * total;
  for (uint32_t v = 0U; v < probs.size(); ++v) {
    const float p = probs[v];
    if (std::isfinite(p) && p > 0.0f) {
      r -= static_cast<double>(p);
      if (r <= 0.0) return v;
    }
  }
  return last_pos;
}

}  // namespace detail

// Generic EAGLE-2 / Medusa best-first confidence-pruned expansion.
// `dist_provider(uint32_t node_idx, uint32_t token_id, uint32_t depth)` returns a
// DraftCandidateDist describing the next-token proposal distribution Q from `node_idx`.
template <typename DistProvider>
[[nodiscard]] inline SpecTokenTree expand_confident_tree_fn(
    uint32_t root_token,
    const TreeExpandConfig& cfg,
    DistProvider&& dist_provider) {
  SpecTokenTree tree{};
  tree.init_root(root_token);

  const uint32_t max_nodes = std::clamp<uint32_t>(cfg.max_nodes, 1U, SpecTokenTree::kMaxNodes);
  if (max_nodes == 1U || cfg.max_depth == 0U || cfg.branch_top_k == 0U) {
    return tree;
  }

  // Wave s11p38: stack-allocated frontier eliminates per-step heap allocation.
  detail::StackFrontier frontier{};

  auto expand_node = [&](uint32_t node_idx) {
    if (tree.depth[node_idx] >= cfg.max_depth) return;
    const dflash2::DraftCandidateDist dist =
        dist_provider(node_idx, tree.token_ids[node_idx], tree.depth[node_idx]);
    tree.set_proposal_dist(node_idx, dist);
    detail::collect_top_edges_for_node(
        static_cast<int32_t>(node_idx), tree.cum_log_prob[node_idx], dist, cfg, frontier);
  };

  expand_node(0U);

  while (tree.node_count < max_nodes && !frontier.empty()) {
    // Select globally highest cumulative log-prob candidate edge (best-first pruning).
    uint32_t best_idx = 0U;
    for (uint32_t fi = 1U; fi < frontier.size; ++fi) {
      const auto& a = frontier.data[best_idx];
      const auto& b = frontier.data[fi];
      const bool b_better = (a.cum_log_prob != b.cum_log_prob)
                                ? (a.cum_log_prob < b.cum_log_prob)
                                : ((a.step_prob != b.step_prob)
                                       ? (a.step_prob < b.step_prob)
                                       : (a.token_id > b.token_id));
      if (b_better) best_idx = fi;
    }
    const detail::CandidateEdge chosen = frontier.data[best_idx];
    frontier.erase_at(best_idx);

    const int32_t new_idx =
        tree.add_child(chosen.parent_idx, chosen.token_id, chosen.step_prob, max_nodes);
    if (new_idx < 0) break;

    if (tree.node_count < max_nodes) {
      expand_node(static_cast<uint32_t>(new_idx));
    }
  }

  return tree;
}

// DFlash-2 direct overload: consumes DFlash-2 parallel step proposal distributions
// (`step_dists[depth]` predicts tokens at depth+1) and builds a confidence-pruned tree
// fitting strictly inside one M=16 WMMA verify pass.
[[nodiscard]] inline SpecTokenTree expand_confident_tree(
    uint32_t root_token,
    std::span<const dflash2::DraftCandidateDist> step_dists,
    const TreeExpandConfig& cfg = TreeExpandConfig{}) {
  return expand_confident_tree_fn(
      root_token, cfg,
      [step_dists](uint32_t /*node_idx*/, uint32_t /*tok*/, uint32_t depth) {
        if (depth < step_dists.size()) {
          return step_dists[depth];
        }
        return dflash2::DraftCandidateDist{};
      });
}

// ============================================================================
// 2. Exact 16x16 Tree Attention Bitmask + RoPE/NoPE Position Offsets
// ============================================================================
struct TreeAttentionMask {
  static constexpr uint32_t kMaxNodes = SpecTokenTree::kMaxNodes;

  // row_mask[i]: bit j is 1 iff query node i may attend to key node j
  // (i.e., j == i or j is an ancestor of i; NEVER siblings or descendants).
  std::array<uint16_t, kMaxNodes> row_mask{};
  // position_offsets[i]: tree depth of node i (0 for root).
  // For SWA layers with NeoX RoPE: pos = base_pos + position_offsets[i].
  // For Global NoPE layers: used for logical causal order / KV slot metadata.
  std::array<uint32_t, kMaxNodes> position_offsets{};
  uint32_t node_count = 0U;

  [[nodiscard]] constexpr bool attends(uint32_t query_node, uint32_t key_node) const noexcept {
    if (query_node >= node_count || key_node >= node_count) return false;
    return ((row_mask[query_node] >> key_node) & 1U) != 0U;
  }

  [[nodiscard]] constexpr std::array<uint32_t, kMaxNodes> global_positions(
      uint32_t base_pos) const noexcept {
    std::array<uint32_t, kMaxNodes> out{};
    for (uint32_t i = 0U; i < node_count; ++i) {
      out[i] = base_pos + position_offsets[i];
    }
    return out;
  }
};

[[nodiscard]] constexpr TreeAttentionMask build_tree_attention_mask(
    const SpecTokenTree& tree) noexcept {
  TreeAttentionMask mask{};
  const uint32_t n = std::min<uint32_t>(tree.node_count, SpecTokenTree::kMaxNodes);
  mask.node_count = n;

  for (uint32_t i = 0U; i < n; ++i) {
    mask.position_offsets[i] = tree.depth[i];
    uint16_t bits = 0U;
    int32_t cur = static_cast<int32_t>(i);
    uint32_t guard = 0U;
    while (cur >= 0 && static_cast<uint32_t>(cur) < n && guard < n) {
      bits = static_cast<uint16_t>(bits | (uint16_t{1U} << static_cast<uint32_t>(cur)));
      cur = tree.parent[static_cast<size_t>(cur)];
      ++guard;
    }
    mask.row_mask[i] = bits;
  }
  return mask;
}

// ============================================================================
// 3. Lossless Tree-Speculative Verifier & KV Compaction Scatter Plan
// ============================================================================
enum class TreeVerifyMode : uint8_t {
  // Exact greedy argmax matching (temperature == 0).
  kGreedy = 0,
  // Exact lossless stochastic match for deterministic confidence-pruned trees
  // (EAGLE-2 / Medusa): draws x ~ target_probs[u]; accepts child c iff tok_c == x,
  // else emits bonus_token = x. Provably Delta-KLD = 0.0 and acceptance-optimal.
  kStochasticExact = 1,
  // Classic SpecInfer residual rejection sampling using node proposal probs q_c:
  // sequentially accepts child c with min(1, r[tok_c] / q_c), subtracting q_c on
  // reject, and samples bonus_token from max(0, p - sum q_c) if all reject.
  kStochasticRejection = 2,
};

struct TreeVerifyResult {
  std::array<uint32_t, SpecTokenTree::kMaxNodes> accepted_node_indices{};  // Includes root [0]
  std::array<uint32_t, SpecTokenTree::kMaxNodes> accepted_tokens{};        // Includes root token
  uint32_t accepted_path_len = 0U;  // Number of accepted nodes including root (>= 1 if valid)
  uint32_t accepted_draft_count = 0U;  // accepted_path_len - 1
  uint32_t bonus_token = 0U;
  uint32_t committed_len = 0U;      // base_pos + accepted_path_len (next root is bonus_token)
  bool reached_leaf = false;
};

[[nodiscard]] inline TreeVerifyResult verify_tree_lossless(
    uint32_t base_pos,
    const SpecTokenTree& tree,
    std::span<const std::span<const float>> target_probs,
    const dflash2::DraftSamplingParams& params,
    std::mt19937_64& rng,
    TreeVerifyMode mode = TreeVerifyMode::kStochasticExact) {
  TreeVerifyResult res{};
  const uint32_t n = std::min<uint32_t>(tree.node_count, SpecTokenTree::kMaxNodes);
  if (n == 0U || target_probs.size() < n) {
    res.committed_len = base_pos;
    return res;
  }

  // Override mode to greedy when temperature <= 1e-6f.
  const TreeVerifyMode eff_mode = params.is_greedy() ? TreeVerifyMode::kGreedy : mode;
  std::uniform_real_distribution<float> uni(0.0f, 1.0f);

  uint32_t cur = 0U;
  res.accepted_node_indices[0] = 0U;
  res.accepted_tokens[0] = tree.token_ids[0];
  res.accepted_path_len = 1U;

  std::array<uint32_t, SpecTokenTree::kMaxNodes> children{};
  std::vector<float> residual_buf;

  for (uint32_t step = 0U; step < SpecTokenTree::kMaxNodes; ++step) {
    const auto p_row = target_probs[cur];
    const uint32_t child_count = tree.collect_children(cur, children);

    if (p_row.empty()) {
      res.reached_leaf = (child_count == 0U);
      break;
    }

    if (eff_mode == TreeVerifyMode::kGreedy) {
      const uint32_t argmax_tok = detail::safe_argmax_probs(p_row);
      bool matched = false;
      for (uint32_t ci = 0U; ci < child_count; ++ci) {
        const uint32_t c_idx = children[ci];
        if (tree.token_ids[c_idx] == argmax_tok) {
          cur = c_idx;
          res.accepted_node_indices[res.accepted_path_len] = c_idx;
          res.accepted_tokens[res.accepted_path_len] = argmax_tok;
          ++res.accepted_path_len;
          matched = true;
          break;
        }
      }
      if (!matched) {
        res.bonus_token = argmax_tok;
        res.reached_leaf = (child_count == 0U);
        break;
      }
      continue;
    }

    if (eff_mode == TreeVerifyMode::kStochasticExact) {
      const uint32_t sampled = detail::sample_categorical_safe(p_row, uni(rng));
      bool matched = false;
      for (uint32_t ci = 0U; ci < child_count; ++ci) {
        const uint32_t c_idx = children[ci];
        if (tree.token_ids[c_idx] == sampled) {
          cur = c_idx;
          res.accepted_node_indices[res.accepted_path_len] = c_idx;
          res.accepted_tokens[res.accepted_path_len] = sampled;
          ++res.accepted_path_len;
          matched = true;
          break;
        }
      }
      if (!matched) {
        res.bonus_token = sampled;
        res.reached_leaf = (child_count == 0U);
        break;
      }
      continue;
    }

    // TreeVerifyMode::kStochasticRejection (SpecInfer sequential residual rejection)
    if (child_count == 0U) {
      res.bonus_token = detail::sample_categorical_safe(p_row, uni(rng));
      res.reached_leaf = true;
      break;
    }

    residual_buf.assign(p_row.begin(), p_row.end());
    for (float& v : residual_buf) {
      if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
    }

    bool accepted_child = false;
    for (uint32_t ci = 0U; ci < child_count; ++ci) {
      const uint32_t c_idx = children[ci];
      const uint32_t c_tok = tree.token_ids[c_idx];
      if (c_tok >= residual_buf.size()) continue;

      float q_c = tree.node_prob[c_idx];
      if (tree.has_proposal_dist[cur]) {
        const float dist_q = tree.proposal_dists[cur].prob_of(c_tok);
        if (dist_q > 0.0f) q_c = dist_q;
      }
      q_c = std::max(q_c, 1e-12f);

      const float r_c = residual_buf[c_tok];
      // Wave s11p34: P0 strict lossless rejection check (never accept r_c == 0 when uni == 0).
      const double accept_prob =
          (std::isfinite(r_c) && std::isfinite(q_c) && r_c > 0.0f && q_c > 0.0f)
              ? std::min(1.0, static_cast<double>(r_c) / static_cast<double>(q_c))
              : 0.0;
      if (static_cast<double>(uni(rng)) < accept_prob) {
        cur = c_idx;
        res.accepted_node_indices[res.accepted_path_len] = c_idx;
        res.accepted_tokens[res.accepted_path_len] = c_tok;
        ++res.accepted_path_len;
        accepted_child = true;
        break;
      }
      if (tree.has_proposal_dist[cur]) {
        const auto& q_dist = tree.proposal_dists[cur];
        const uint32_t lim = std::min<uint32_t>(q_dist.count, DFlash2Config::kSelectorTopK);
        // Wave s11p38: deduplicate q_dist by token_id (keep max prob) so duplicate entries
        // cannot subtract mass twice from residual_buf.
        std::array<uint32_t, DFlash2Config::kSelectorTopK> seen_tok{};
        std::array<float, DFlash2Config::kSelectorTopK> seen_prob{};
        uint32_t seen_cnt = 0U;
        for (uint32_t qi = 0U; qi < lim; ++qi) {
          const uint32_t qt = q_dist.token_ids[qi];
          const float qp = q_dist.probs[qi];
          if (qt >= residual_buf.size() || !std::isfinite(qp) || qp <= 0.0f) continue;
          bool found = false;
          for (uint32_t si = 0U; si < seen_cnt; ++si) {
            if (seen_tok[si] == qt) {
              if (qp > seen_prob[si]) seen_prob[si] = qp;
              found = true;
              break;
            }
          }
          if (!found) {
            seen_tok[seen_cnt] = qt;
            seen_prob[seen_cnt] = qp;
            ++seen_cnt;
          }
        }
        for (uint32_t si = 0U; si < seen_cnt; ++si) {
          residual_buf[seen_tok[si]] = std::max(0.0f, residual_buf[seen_tok[si]] - seen_prob[si]);
        }
      } else if (std::isfinite(r_c) && std::isfinite(q_c)) {
        residual_buf[c_tok] = std::max(0.0f, r_c - q_c);
      }
    }

    if (!accepted_child) {
      double res_sum = 0.0;
      for (float v : residual_buf) {
        if (std::isfinite(v) && v > 0.0f) {
          res_sum += static_cast<double>(v);
        }
      }
      if (!std::isfinite(res_sum) || res_sum <= 1e-12) {
        res.bonus_token = detail::sample_categorical_safe(p_row, uni(rng));
      } else {
        res.bonus_token = detail::sample_categorical_safe(residual_buf, uni(rng));
      }
      break;
    }
  }

  res.accepted_draft_count = (res.accepted_path_len > 0U) ? (res.accepted_path_len - 1U) : 0U;
  res.committed_len = base_pos + res.accepted_path_len;
  return res;
}

// ============================================================================
// KV Cache Compaction Plan for Accepted Tree Nodes
// ============================================================================
struct KvCompactPlan {
  static constexpr uint32_t kMaxNodes = SpecTokenTree::kMaxNodes;

  std::array<uint32_t, kMaxNodes> src_tree_node{};  // Scratch KV offset in verify batch
  std::array<uint32_t, kMaxNodes> dst_kv_slot{};    // Committed KV cache slot
  uint32_t count = 0U;                              // Number of accepted nodes to scatter-copy
  uint32_t new_committed_len = 0U;                  // kv_base_slot + count
  uint16_t accepted_mask = 0U;                      // Bit i set iff tree node i is committed
  uint16_t discarded_mask = 0U;                     // Bit i set iff tree node i is dropped
};

[[nodiscard]] constexpr KvCompactPlan compact_accepted_kv_indices(
    const TreeVerifyResult& verify_res,
    uint32_t kv_base_slot,
    uint32_t num_tree_nodes) noexcept {
  KvCompactPlan plan{};
  const uint32_t total_nodes = std::min<uint32_t>(num_tree_nodes, KvCompactPlan::kMaxNodes);
  const uint32_t accepted_len =
      std::min<uint32_t>(verify_res.accepted_path_len, total_nodes);

  plan.count = accepted_len;
  plan.new_committed_len = kv_base_slot + accepted_len;

  uint16_t acc_mask = 0U;
  for (uint32_t i = 0U; i < accepted_len; ++i) {
    const uint32_t src_node = verify_res.accepted_node_indices[i];
    plan.src_tree_node[i] = src_node;
    plan.dst_kv_slot[i] = kv_base_slot + i;
    if (src_node < KvCompactPlan::kMaxNodes) {
      acc_mask = static_cast<uint16_t>(acc_mask | (uint16_t{1U} << src_node));
    }
  }
  plan.accepted_mask = acc_mask;

  const uint16_t all_mask =
      (total_nodes == 16U) ? uint16_t{0xFFFFU}
                           : static_cast<uint16_t>((uint16_t{1U} << total_nodes) - 1U);
  plan.discarded_mask = static_cast<uint16_t>(all_mask & static_cast<uint16_t>(~acc_mask));
  return plan;
}

// Utility: applies a KvCompactPlan to a row-major scratch KV buffer [num_nodes, row_elems]
// and writes accepted rows contiguously into committed_kv starting at row 0 of the slice
// (caller passes slice offset at kv_base_slot * row_elems, or full buffer with dst_kv_slot).
template <typename T>
inline void scatter_compact_kv_rows(const KvCompactPlan& plan,
                                    std::span<const T> scratch_kv,
                                    std::span<T> committed_kv,
                                    size_t row_elems) noexcept {
  if (row_elems == 0U) return;
  for (uint32_t i = 0U; i < plan.count; ++i) {
    const size_t src_off = static_cast<size_t>(plan.src_tree_node[i]) * row_elems;
    const size_t dst_off = static_cast<size_t>(plan.dst_kv_slot[i]) * row_elems;
    if (src_off + row_elems <= scratch_kv.size() &&
        dst_off + row_elems <= committed_kv.size()) {
      std::copy_n(scratch_kv.data() + src_off, row_elems, committed_kv.data() + dst_off);
    }
  }
}

}  // namespace strata::glimmer::tree_spec
