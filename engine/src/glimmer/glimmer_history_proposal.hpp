#pragma once

#include "glimmer_config.hpp"
#include "../spec/hybrid_ngram_ctrl.hpp"
#include "../spec/strata_0236_dual_suffix_drafter.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::glimmer {

// Request-local, linear greedy verification only. The last history token is
// the current anchor, including the first target token emitted by prefill.
class HistoryProposal {
  using Index = spec::DualOrderSuffixDrafter;
  using Control = spec::HybridNgramControl;
  static constexpr size_t kWindow = 16384;
  Index index_;
  Control control_;
  bool enabled_;
  bool copied_ = false;
  bool full_neural_ = false;
  bool first_round_ = true;
  bool protect_prefix_ = false;

 public:
  HistoryProposal(bool enabled, const std::vector<int32_t>& prompt, int32_t anchor)
      : enabled_(enabled) {
    if (!enabled_) return;
    const size_t count = std::min(prompt.size(), kWindow);
    if (count) index_.reset(prompt.data() + (prompt.size() - count), count);
    index_.append_token(anchor);
  }

  bool propose(int width, std::vector<int32_t>& block) {
    copied_ = false;
    if (!enabled_ || protect_prefix_ || control_.paused() || width < 2 ||
        width > static_cast<int>(DFlash2Config::kBlockSize)) return false;
    std::array<int32_t, DFlash2Config::kBlockSize> proposal;
    Index::MatchMeta meta;
    const auto need = static_cast<size_t>(width - 1);
    const size_t found = index_.propose(proposal.data() + 1, need, &meta);
    if (!found || meta.match_len < Index::kLongOrder) return false;
    // A full neural round is already near the verify ceiling. A wrong
    // substitution costs another target pass, far more than one draft.
    if (full_neural_ && meta.match_len < static_cast<size_t>(width)) return false;
    // Only extend a short continuation when a complete period is present
    // twice. Otherwise let DFlash predict beyond the end of history.
    if (found < need && meta.match_len < found) return false;
    if (!control_.should_preempt_neural(width - 1, static_cast<int>(meta.match_len),
                                        meta.from_cursor, true)) return false;
    proposal[0] = index_.history().back();
    for (size_t i = found; i < need; ++i) proposal[i + 1] = proposal[i + 1 - found];
    block.assign(proposal.begin(), proposal.begin() + width);
    copied_ = true;
    return true;
  }

  // Commit the verified prefix and one target bonus token, never the rejected tail.
  int commit(std::span<const int32_t> block, std::span<const int32_t> target) {
    if (block.empty() || block.size() > DFlash2Config::kBlockSize || target.size() < block.size()) return 0;
    size_t count = 1;
    while (count < block.size() && block[count] == target[count - 1]) ++count;
    if (enabled_) {
      full_neural_ = !copied_ && count == block.size();
      // A perfect opening often just reproduces the unedited prefix.
      // Leave the next prediction to the neural draft before copying.
      protect_prefix_ = first_round_ && full_neural_;
      first_round_ = false;
      if (copied_) control_.observe_copy(static_cast<int>(count - 1), count == block.size());
      else control_.observe_neural();
      if (index_.size() + count > 2 * kWindow) {
        const auto& ids = index_.history();
        const std::vector<int32_t> tail(ids.end() - kWindow, ids.end());
        index_.reset(tail);
      }
      for (int32_t token : target.first(count)) index_.append_token(token);
    }
    return static_cast<int>(count);
  }

  bool copied() const noexcept { return copied_; }
  int64_t copy_rounds() const noexcept { return control_.stats().copy_rounds; }
};

}  // namespace strata::glimmer
