#pragma once

#include "nemochonk_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>

namespace strata::nemochonk {

// Adaptive MTP Speculative Decoding Controller (K in {0, 1, 2, 3}) for NemoChonk-Nano-95B-A7B.
// Empirical RX 7800 XT / consumer hybrid-offload tuning:
//   - K=1 (61-63% accept) and K=2 (47-48% accept) yield net speedups;
//   - K=3 drops acceptance to ~33% and wastes DDR5/PCIe expert bandwidth unless acceptance is high.
// Also tracks dual-TTFT telemetry:
//   - ttft_first_token_ms (start of [THINK])
//   - ttft_first_visible_answer_ms (first non-whitespace content after [/THINK])
class AdaptiveMtpController {
 public:
  explicit AdaptiveMtpController(uint32_t initial_k = 2,
                                 uint32_t max_k = 3,
                                 float ema_alpha = 0.25f)
      : current_k_(std::min<uint32_t>(initial_k, std::min<uint32_t>(max_k, 3U))),
        max_k_(std::min<uint32_t>(max_k, 3U)),
        ema_alpha_(std::isfinite(ema_alpha) ? std::clamp(ema_alpha, 0.05f, 0.95f) : 0.25f) {}

  uint32_t current_draft_k() const { return current_k_; }
  float ema_accept_rate() const { return ema_accept_; }
  uint64_t total_drafted() const { return total_drafted_; }
  uint64_t total_accepted() const { return total_accepted_; }

  // Update controller after a speculative verification step with `drafted` (1..3) and `accepted` (0..drafted).
  uint32_t observe(uint32_t drafted, uint32_t accepted) {
    if (drafted == 0 || accepted > drafted) return current_k_;
    total_drafted_ += drafted;
    total_accepted_ += accepted;
    const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
    if (!initialized_) {
      ema_accept_ = rate;
      initialized_ = true;
    } else {
      ema_accept_ = ema_alpha_ * rate + (1.0f - ema_alpha_) * ema_accept_;
    }

    // Hysteresis thresholds tuned to avoid thrashing and protect DDR5 MoE bandwidth:
    if (ema_accept_ < 0.22f) {
      current_k_ = 0; // Disable MTP temporarily when speculative waste dominates
    } else if (ema_accept_ < 0.42f) {
      current_k_ = std::min<uint32_t>(1U, max_k_);
    } else if (ema_accept_ < 0.68f) {
      current_k_ = std::min<uint32_t>(2U, max_k_);
    } else {
      current_k_ = std::min<uint32_t>(3U, max_k_);
    }
    return current_k_;
  }

  // Re-probe MTP=1 periodically after cooldown when disabled.
  void maybe_reprobe_after_steps(uint32_t normal_steps_elapsed, uint32_t reprobe_interval = 32) {
    if (current_k_ == 0 && max_k_ >= 1 && reprobe_interval > 0 &&
        normal_steps_elapsed >= reprobe_interval) {
      current_k_ = 1;
    }
  }

 private:
  uint32_t current_k_ = 2;
  uint32_t max_k_ = 3;
  float ema_alpha_ = 0.25f;
  float ema_accept_ = 0.50f;
  bool initialized_ = false;
  uint64_t total_drafted_ = 0;
  uint64_t total_accepted_ = 0;
};

// Streaming [THINK]...[/THINK] splitter handling tags split arbitrarily across SSE chunks.
class ThinkStreamTracker {
 public:
  void feed(std::string_view chunk, double elapsed_ms, std::string* out_reasoning,
            std::string* out_answer) {
    if (out_reasoning) out_reasoning->clear();
    if (out_answer) out_answer->clear();
    if (ttft_first_token_ms_ < 0.0 && !chunk.empty()) {
      ttft_first_token_ms_ = elapsed_ms;
    }

    std::string text = pending_;
    if (!chunk.empty()) text.append(chunk.data(), chunk.size());
    pending_.clear();

    std::string_view remaining(text);
    while (!remaining.empty()) {
      const std::string_view tag = in_think_ ? kCloseTag : kOpenTag;
      const size_t pos = remaining.find(tag);
      std::string_view head;
      if (pos != std::string::npos) {
        head = remaining.substr(0, pos);
        remaining.remove_prefix(pos + tag.size());
      } else {
        size_t keep = 0;
        for (size_t n = tag.size() - 1; n > 0; --n) {
          if (remaining.size() >= n && remaining.substr(remaining.size() - n) == tag.substr(0, n)) {
            keep = n;
            break;
          }
        }
        const size_t cut = remaining.size() - keep;
        head = remaining.substr(0, cut);
        pending_ = remaining.substr(cut);
        remaining = {};
      }

      if (in_think_) {
        reasoning_chars_ += head.size();
        if (out_reasoning) *out_reasoning += head;
      } else {
        answer_chars_ += head.size();
        if (ttft_first_visible_answer_ms_ < 0.0 && has_non_ws(head)) {
          ttft_first_visible_answer_ms_ = elapsed_ms;
        }
        if (out_answer) *out_answer += head;
      }

      if (pos != std::string::npos) {
        in_think_ = !in_think_;
      }
    }
  }

  void flush(double elapsed_ms, std::string* out_reasoning, std::string* out_answer) {
    if (out_reasoning) out_reasoning->clear();
    if (out_answer) out_answer->clear();
    if (pending_.empty()) return;
    if (in_think_) {
      reasoning_chars_ += pending_.size();
      if (out_reasoning) *out_reasoning = pending_;
    } else {
      answer_chars_ += pending_.size();
      if (ttft_first_visible_answer_ms_ < 0.0 && has_non_ws(pending_)) {
        ttft_first_visible_answer_ms_ = elapsed_ms;
      }
      if (out_answer) *out_answer = pending_;
    }
    pending_.clear();
  }

  double ttft_first_token_ms() const { return ttft_first_token_ms_; }
  double ttft_first_visible_answer_ms() const { return ttft_first_visible_answer_ms_; }
  size_t reasoning_chars() const { return reasoning_chars_; }
  size_t answer_chars() const { return answer_chars_; }

 private:
  static bool has_non_ws(std::string_view sv) {
    for (char c : sv) {
      if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return true;
    }
    return false;
  }

  static constexpr std::string_view kOpenTag = "[THINK]";
  static constexpr std::string_view kCloseTag = "[/THINK]";
  bool in_think_ = false;
  std::string pending_;
  double ttft_first_token_ms_ = -1.0;
  double ttft_first_visible_answer_ms_ = -1.0;
  size_t reasoning_chars_ = 0;
  size_t answer_chars_ = 0;
};

} // namespace strata::nemochonk
