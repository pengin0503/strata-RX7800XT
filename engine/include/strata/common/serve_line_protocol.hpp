#pragma once

// engine/include/strata/common/serve_line_protocol.hpp
// Shared stdin/stdout line-protocol helpers extracted from q4_serve.hpp:
// AsyncLineInput (detached reader thread with shared_ptr<State> teardown safety,
// lock-free has_lines/eof fast paths, 1-slot spare buffer recycling), pct_decode,
// zero-copy token ID list parsing, and common GEN key=value sampling parameter parsing.

#include <atomic>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <vector>

namespace strata::common {

// Asynchronous line reader over an input stream (default std::cin):
//   - STOP sets `stop` atomically without queuing a line.
//   - QUIT is queued and stops the reader loop.
//   - shared_ptr<State> keeps state alive if the owner exits while getline() is blocked.
class AsyncLineInput {
  static constexpr size_t kMaxSpareBytes = 4ULL * 1024ULL * 1024ULL;

  struct State {
    std::atomic<bool> started{false};
    std::atomic<bool> stop{false};
    std::atomic<bool> has_lines{false};
    std::atomic<bool> eof_flag{false};
    std::mutex mutex;
    std::condition_variable ready;
    std::deque<std::string> lines;
    std::string spare;  // 1-slot recycled line buffer to avoid per-request reallocations
  };

  std::shared_ptr<State> state_ = std::make_shared<State>();

  static void recycle_locked(State& st, std::string& out) noexcept {
    out.clear();
    if (out.capacity() > st.spare.capacity() && out.capacity() <= kMaxSpareBytes) {
      st.spare.swap(out);
    }
  }

  static void pop_front_locked(State& st, std::string& out) noexcept {
    recycle_locked(st, out);
    out = std::move(st.lines.front());
    st.lines.pop_front();
    st.has_lines.store(!st.lines.empty(), std::memory_order_release);
  }

 public:
  AsyncLineInput() = default;
  AsyncLineInput(const AsyncLineInput&) = delete;
  AsyncLineInput& operator=(const AsyncLineInput&) = delete;
  AsyncLineInput(AsyncLineInput&&) = delete;
  AsyncLineInput& operator=(AsyncLineInput&&) = delete;

  std::atomic<bool>& stop = state_->stop;

  void start(std::istream& in = std::cin) {
    if (state_->started.exchange(true, std::memory_order_acq_rel)) return;
    std::thread([state = state_, in_ptr = &in] {
      std::string line;
      line.reserve(4096U);
      while (std::getline(*in_ptr, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "STOP") {
          state->stop.store(true, std::memory_order_relaxed);
          continue;
        }
        const bool quit = (line == "QUIT");
        {
          std::lock_guard<std::mutex> lk(state->mutex);
          state->lines.push_back(std::move(line));
          state->has_lines.store(true, std::memory_order_release);
          line.clear();
          if (state->spare.capacity() > line.capacity()) {
            line.swap(state->spare);
            line.clear();
          }
          state->ready.notify_one();
        }
        if (quit) break;
      }
      std::lock_guard<std::mutex> lk(state->mutex);
      std::string{}.swap(state->spare);
      state->eof_flag.store(true, std::memory_order_release);
      state->ready.notify_all();
    }).detach();
  }

  bool has_lines() const noexcept {
    return state_->has_lines.load(std::memory_order_acquire);
  }

  bool eof() const noexcept {
    return state_->eof_flag.load(std::memory_order_acquire);
  }

  // Non-blocking pop; lock-free when queue is empty.
  bool try_next(std::string& out) {
    if (!state_->has_lines.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(state_->mutex);
    if (state_->lines.empty()) {
      state_->has_lines.store(false, std::memory_order_release);
      return false;
    }
    pop_front_locked(*state_, out);
    return true;
  }

  // True when stream is at EOF and all queued lines have been consumed (lock-free while open).
  bool at_eof() const {
    if (!state_->eof_flag.load(std::memory_order_acquire)) return false;
    std::lock_guard<std::mutex> lk(state_->mutex);
    return state_->eof_flag.load(std::memory_order_relaxed) && state_->lines.empty();
  }

  // Blocking pop; returns false at EOF with no queued lines remaining.
  bool next(std::string& out) {
    std::unique_lock<std::mutex> lk(state_->mutex);
    state_->ready.wait(lk, [this] {
      return !state_->lines.empty() || state_->eof_flag.load(std::memory_order_relaxed);
    });
    if (state_->lines.empty()) return false;
    pop_front_locked(*state_, out);
    return true;
  }

  // Timed blocking pop; returns true if a line was received, false on timeout or EOF with empty queue.
  template <typename Rep, typename Period>
  bool wait_next_for(std::string& out, std::chrono::duration<Rep, Period> timeout) {
    std::unique_lock<std::mutex> lk(state_->mutex);
    if (!state_->ready.wait_for(lk, timeout, [this] {
          return !state_->lines.empty() || state_->eof_flag.load(std::memory_order_relaxed);
        })) {
      return false;
    }
    if (state_->lines.empty()) return false;
    pop_front_locked(*state_, out);
    return true;
  }
};

namespace detail {

inline int hex_digit(char c) noexcept {
  if (c >= '0' && c <= '9') return static_cast<int>(c - '0');
  if (c >= 'a' && c <= 'f') return static_cast<int>(c - 'a') + 10;
  if (c >= 'A' && c <= 'F') return static_cast<int>(c - 'A') + 10;
  return -1;
}

inline bool copy_short_cstr(std::string_view v, char (&buf)[128]) noexcept {
  if (v.empty() || v.size() >= sizeof(buf)) return false;
  if (std::memchr(v.data(), '\0', v.size()) != nullptr) return false;
  std::memcpy(buf, v.data(), v.size());
  buf[v.size()] = '\0';
  return true;
}

}  // namespace detail

// Percent-decode protocol strings (%20 -> space, %25 -> '%', any %XX -> byte).
inline std::string pct_decode(std::string_view s) {
  auto pct=s.find('%');
  if(pct==std::string_view::npos) return std::string(s);
  std::string out;
  out.reserve(s.size());
  size_t start=0;
  while(pct!=std::string_view::npos) {
    if(pct>start) out.append(s.data()+start,pct-start);
    if(s.size()-pct>=3) {
      const int hi=detail::hex_digit(s[pct+1]), lo=detail::hex_digit(s[pct+2]);
      if(hi>=0 && lo>=0) {
        out.push_back(static_cast<char>((hi<<4)|lo));
        start=pct+3;
        pct=s.find('%',start);
        continue;
      }
    }
    out.push_back('%');
    start=pct+1;
    pct=s.find('%',start);
  }
  if(start<s.size()) out.append(s.data()+start,s.size()-start);
  return out;
}

// Zero-copy comma-separated integer list parser (e.g. "1,2,3").
template <typename IntT = int>
inline bool parse_token_id_list(std::string_view ids,
                                std::vector<IntT>& out,
                                std::string* err = nullptr) {
  out.clear();
  if (ids.empty()) {
    if (err) *err = "bad token id list";
    return false;
  }
  out.reserve(ids.size() / 4U + 1U);
  const char* p = ids.data();
  const char* const end = p + ids.size();
  while (p < end) {
    IntT v{};
    const auto [ptr, ec] = std::from_chars(p, end, v);
    if (ec != std::errc{} || ptr == p) {
      out.clear();
      if (err) *err = "bad token id list";
      return false;
    }
    if constexpr (std::is_signed_v<IntT>) {
      if (v < 0) {
        out.clear();
        if (err) *err = "bad token id list";
        return false;
      }
    }
    out.push_back(v);
    p = ptr;
    if (p < end) {
      if (*p != ',') {
        out.clear();
        if (err) *err = "bad token id list";
        return false;
      }
      ++p;
      if (p == end) {
        out.clear();
        if (err) *err = "bad token id list";
        return false;
      }
    }
  }
  return true;
}

struct CommonGenSamplingParams {
  float temperature = 0.0f;
  float top_p = 1.0f;
  float min_p = 0.0f;
  int top_k = 64;
  uint64_t seed = 0ULL;
  float pen_repeat = 1.0f;
  float pen_freq = 0.0f;
  float pen_present = 0.0f;
  int pen_last_n = 64;
  int pen_from = -1;
  float think_temp = -1.0f;
  float answer_temp = -1.0f;
  int think_start_id = -1;
  int think_end_id = -1;
};

enum class CommonKvStatus : uint8_t {
  Handled = 0,
  NotHandled = 1,
  Error = 2,
};

// Parses common GEN key=value sampling/penalty/phase parameters.
// Returns Handled if recognized and valid, Error (setting `err`) if recognized and invalid,
// or NotHandled if the key is engine-specific.
inline CommonKvStatus parse_common_kv(std::string_view key,
                                      std::string_view val,
                                      CommonGenSamplingParams& out,
                                      std::string& err) {
  auto chk_f = [&](float& dst) -> bool {
    char buf[128];
    if (!detail::copy_short_cstr(val, buf) ||
        !(val.front() == '-' || (val.front() >= '0' && val.front() <= '9'))) {
      err = "invalid or non-finite value for " + std::string(key);
      return false;
    }
    for (char c : val) {
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == 'x' || c == 'X') {
        err = "invalid or non-finite value for " + std::string(key);
        return false;
      }
    }
    char* fe = nullptr;
    const int saved_errno = errno;
    errno = 0;
    double d = std::strtod(buf, &fe);
    const int parse_errno = errno;
    errno = saved_errno;
    const bool float_overflow =
        !std::isfinite(d) ||
        std::abs(d) > static_cast<double>(std::numeric_limits<float>::max());
    if (fe == buf || *fe != '\0' || float_overflow ||
        (parse_errno == ERANGE && std::abs(d) > 1.0)) {
      err = "invalid or non-finite value for " + std::string(key);
      return false;
    }
    if (d == 0.0) d = 0.0;  // canonicalize -0.0 to +0.0
    dst = static_cast<float>(d);
    return true;
  };

  auto chk_i = [&](int& dst) -> bool {
    char buf[128];
    if (!detail::copy_short_cstr(val, buf) ||
        !(val.front() == '-' || (val.front() >= '0' && val.front() <= '9'))) {
      err = "invalid integer value for " + std::string(key);
      return false;
    }
    char* ie = nullptr;
    const int saved_errno = errno;
    errno = 0;
    const long long iv = std::strtoll(buf, &ie, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (parse_errno == ERANGE || ie == buf || *ie != '\0' || iv < INT_MIN || iv > INT_MAX) {
      err = "invalid integer value for " + std::string(key);
      return false;
    }
    dst = static_cast<int>(iv);
    return true;
  };

  if (key == "temperature") {
    return chk_f(out.temperature) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "top_p") {
    return chk_f(out.top_p) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "top_k") {
    int tk = 64;
    if (!chk_i(tk)) return CommonKvStatus::Error;
    out.top_k = (tk <= 0 || tk > 64) ? 64 : tk;
    return CommonKvStatus::Handled;
  }
  if (key == "min_p") {
    return chk_f(out.min_p) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "seed") {
    char buf[128];
    if (!detail::copy_short_cstr(val, buf)) {
      err = "invalid seed";
      return CommonKvStatus::Error;
    }
    for (char c : val) {
      if (c < '0' || c > '9') {
        err = "invalid seed";
        return CommonKvStatus::Error;
      }
    }
    char* se = nullptr;
    const int saved_errno = errno;
    errno = 0;
    const unsigned long long sv_u = std::strtoull(buf, &se, 10);
    const int parse_errno = errno;
    errno = saved_errno;
    if (parse_errno == ERANGE || se == buf || *se != '\0') {
      err = "invalid seed";
      return CommonKvStatus::Error;
    }
    out.seed = static_cast<uint64_t>(sv_u);
    return CommonKvStatus::Handled;
  }
  if (key == "penalty_repeat") {
    float pr = 0.0f;
    if (!chk_f(pr)) return CommonKvStatus::Error;
    if (!(pr > 0.0f)) {
      err = "penalty_repeat must be > 0";
      return CommonKvStatus::Error;
    }
    out.pen_repeat = pr;
    return CommonKvStatus::Handled;
  }
  if (key == "penalty_freq") {
    return chk_f(out.pen_freq) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "penalty_present") {
    return chk_f(out.pen_present) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "penalty_last_n") {
    return chk_i(out.pen_last_n) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "pen_from") {
    return chk_i(out.pen_from) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "think_temp") {
    return chk_f(out.think_temp) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "answer_temp") {
    return chk_f(out.answer_temp) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "think_start_id") {
    return chk_i(out.think_start_id) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  if (key == "think_end_id") {
    return chk_i(out.think_end_id) ? CommonKvStatus::Handled : CommonKvStatus::Error;
  }
  return CommonKvStatus::NotHandled;
}

}  // namespace strata::common
