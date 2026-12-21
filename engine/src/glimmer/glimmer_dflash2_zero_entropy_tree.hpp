#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::df2_tree {

static constexpr uint32_t kMaxTreeNodes = 16;
static constexpr uint32_t kNumDraftPositions = kMaxTreeNodes - 1;

struct TreeSpec16 {
  uint32_t num_nodes = 0;  // <= 16
  std::array<int32_t, kMaxTreeNodes> tokens{};
  std::array<uint8_t, kMaxTreeNodes> parent{};
  std::array<uint8_t, kMaxTreeNodes> depth{};
  std::array<uint16_t, kMaxTreeNodes> ancestor_mask{};
};

struct TreeVerifyResult {
  uint32_t accepted_len = 0;  // 1 <= accepted_len <= 16
  int32_t bonus_token = 0;    // target_argmax[last_accepted_node]
  uint8_t last_accepted_node = 0;
  // Exact lossless emitted token sequence: [matched_drafts..., bonus_token]
  std::array<int32_t, kMaxTreeNodes> accepted_tokens{};
  // Node indices in [0, tree.num_nodes) along the accepted path for KV compaction
  std::array<uint8_t, kMaxTreeNodes> accepted_node_indices{};
};

// Build a standard linear chain of 16 nodes: [anchor, top1[0], ..., top1[14]].
// Matches standard DFlash-2 verify/accept behavior when tree branching is disabled.
inline TreeSpec16 build_chain_tree16(
    int32_t anchor_token,
    const int32_t top1[kNumDraftPositions]) noexcept {
  TreeSpec16 tree{};
  tree.num_nodes = kMaxTreeNodes;

  tree.tokens[0] = anchor_token;
  tree.parent[0] = 0;
  tree.depth[0] = 0;
  tree.ancestor_mask[0] = 1u;

  for (uint32_t i = 1; i < kMaxTreeNodes; ++i) {
    tree.tokens[i] = top1[i - 1];
    tree.parent[i] = static_cast<uint8_t>(i - 1);
    tree.depth[i] = static_cast<uint8_t>(i);
    tree.ancestor_mask[i] =
        static_cast<uint16_t>(tree.ancestor_mask[i - 1] | (1u << i));
  }
  return tree;
}

// Build a 16-node Zero-Entropy speculative tree (lxe/inference-optimization style).
// Identifies the lowest-margin (highest-uncertainty) early draft positions where
// margin[p] < margin_threshold and top2[p] != top1[p], and allocates 2nd-best
// branch nodes within the 16-node budget by trimming the tail of the primary chain.
// Every branch node r has parent[r] = p < r, depth[r] = p + 1, and exact 16-bit
// causal ancestor_mask[r] with bit r set and ancestor_mask[r] < (1u << (r + 1)).
inline TreeSpec16 build_zero_entropy_tree16(
    int32_t anchor_token,
    const int32_t top1[kNumDraftPositions],
    const int32_t top2[kNumDraftPositions],
    const float margin[kNumDraftPositions],
    float margin_threshold = 2.0f,
    uint32_t max_branches = 4,
    bool enabled = true) noexcept {
  if (!enabled || max_branches == 0) {
    return build_chain_tree16(anchor_token, top1);
  }

  struct Candidate {
    uint8_t pos;
    float margin_val;
  };

  std::array<Candidate, kNumDraftPositions> candidates{};
  uint32_t num_candidates = 0;
  for (uint32_t p = 0; p < kNumDraftPositions; ++p) {
    if (std::isfinite(margin[p]) && margin[p] < margin_threshold &&
        top2[p] >= 0 && top2[p] != top1[p]) {
      candidates[num_candidates++] =
          Candidate{static_cast<uint8_t>(p), margin[p]};
    }
  }

  if (num_candidates == 0) {
    return build_chain_tree16(anchor_token, top1);
  }

  // Sort by lowest margin first; tie-break toward earlier draft positions.
  std::sort(candidates.begin(),
            candidates.begin() + static_cast<std::ptrdiff_t>(num_candidates),
            [](const Candidate& a, const Candidate& b) {
              if (a.margin_val != b.margin_val) {
                return a.margin_val < b.margin_val;
              }
              return a.pos < b.pos;
            });

  // Allocate branch nodes while keeping every branch's parent inside the
  // remaining primary chain and preserving its primary sibling (p + 1 <= primary_draft_len).
  const uint32_t branch_cap = std::min(max_branches, kNumDraftPositions - 1);
  std::array<uint8_t, kNumDraftPositions> selected_pos{};
  uint32_t num_branches = 0;
  uint32_t primary_draft_len = kNumDraftPositions;
  uint32_t max_selected_parent = 0;

  for (uint32_t i = 0; i < num_candidates && num_branches < branch_cap; ++i) {
    const uint32_t p = candidates[i].pos;
    if (primary_draft_len <= 1) {
      break;
    }
    const uint32_t new_primary_len = primary_draft_len - 1;
    const uint32_t needed_max_parent =
        (num_branches == 0) ? p : std::max(max_selected_parent, p);
    if (needed_max_parent < new_primary_len) {
      selected_pos[num_branches++] = static_cast<uint8_t>(p);
      max_selected_parent = needed_max_parent;
      primary_draft_len = new_primary_len;
    }
  }

  if (num_branches == 0) {
    return build_chain_tree16(anchor_token, top1);
  }

  // Order selected branch positions deterministically from shallowest to deepest.
  std::sort(selected_pos.begin(),
            selected_pos.begin() + static_cast<std::ptrdiff_t>(num_branches));

  TreeSpec16 tree{};
  tree.num_nodes = kMaxTreeNodes;

  // Root (anchor)
  tree.tokens[0] = anchor_token;
  tree.parent[0] = 0;
  tree.depth[0] = 0;
  tree.ancestor_mask[0] = 1u;

  // Primary chain: nodes 1..primary_draft_len
  for (uint32_t i = 1; i <= primary_draft_len; ++i) {
    tree.tokens[i] = top1[i - 1];
    tree.parent[i] = static_cast<uint8_t>(i - 1);
    tree.depth[i] = static_cast<uint8_t>(i);
    tree.ancestor_mask[i] =
        static_cast<uint16_t>(tree.ancestor_mask[i - 1] | (1u << i));
  }

  // Alternative (top2) branch nodes: nodes primary_draft_len+1 .. 15
  uint32_t next_idx = primary_draft_len + 1;
  for (uint32_t b = 0; b < num_branches; ++b) {
    const uint8_t p = selected_pos[b];
    tree.tokens[next_idx] = top2[p];
    tree.parent[next_idx] = p;
    tree.depth[next_idx] = static_cast<uint8_t>(p + 1);
    tree.ancestor_mask[next_idx] =
        static_cast<uint16_t>(tree.ancestor_mask[p] | (1u << next_idx));
    ++next_idx;
  }

  return tree;
}

// Verify all structural and causal-mask invariants of a TreeSpec16.
inline bool validate_tree_invariants(const TreeSpec16& tree) noexcept {
  if (tree.num_nodes == 0 || tree.num_nodes > kMaxTreeNodes) {
    return false;
  }
  if (tree.parent[0] != 0 || tree.depth[0] != 0 || tree.ancestor_mask[0] != 1u) {
    return false;
  }
  for (uint32_t r = 1; r < tree.num_nodes; ++r) {
    const uint8_t par = tree.parent[r];
    if (par >= r) {
      return false;
    }
    if (tree.depth[r] != static_cast<uint8_t>(tree.depth[par] + 1)) {
      return false;
    }
    const uint16_t expected_mask =
        static_cast<uint16_t>(tree.ancestor_mask[par] | (1u << r));
    if (tree.ancestor_mask[r] != expected_mask) {
      return false;
    }
  }
  return true;
}

// Lossless greedy verification over a TreeSpec16.
// Walks from root node 0 following child nodes matching target_argmax[cur].
// Returns:
//   - accepted_len in [1, tree.num_nodes] (accepted drafts + 1 bonus token)
//   - bonus_token = target_argmax[last_accepted_node]
//   - accepted_tokens[0..accepted_len-1] = [matched_drafts..., bonus_token]
//   - accepted_node_indices[0..accepted_len-1] = visited node indices for KV compaction
inline TreeVerifyResult verify_zero_entropy_tree16_greedy(
    const TreeSpec16& tree,
    const int32_t target_argmax[kMaxTreeNodes]) noexcept {
  TreeVerifyResult res{};
  if (tree.num_nodes == 0 || tree.num_nodes > kMaxTreeNodes) {
    return res;
  }

  uint32_t cur = 0;
  res.accepted_node_indices[0] = 0;
  res.accepted_len = 1;

  while (res.accepted_len < kMaxTreeNodes) {
    const int32_t wanted = target_argmax[cur];
    uint32_t matched_child = kMaxTreeNodes;
    for (uint32_t c = cur + 1; c < tree.num_nodes; ++c) {
      if (tree.parent[c] == static_cast<uint8_t>(cur) &&
          tree.tokens[c] == wanted) {
        matched_child = c;
        break;
      }
    }
    if (matched_child == kMaxTreeNodes) {
      break;
    }
    res.accepted_tokens[res.accepted_len - 1] = wanted;
    res.accepted_node_indices[res.accepted_len] =
        static_cast<uint8_t>(matched_child);
    ++res.accepted_len;
    cur = matched_child;
  }

  res.last_accepted_node = static_cast<uint8_t>(cur);
  res.bonus_token = target_argmax[cur];
  res.accepted_tokens[res.accepted_len - 1] = res.bonus_token;
  return res;
}

}  // namespace strata::glimmer::df2_tree
