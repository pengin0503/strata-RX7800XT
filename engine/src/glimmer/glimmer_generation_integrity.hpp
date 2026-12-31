#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>

namespace strata::glimmer::generation_integrity {

// #12315: retain the original [M,5,H] coordinates, but do not pack prompt
// rows older than the draft attention window. Verification still uses all taps.
struct TapPackSlice {
  size_t input_elements{}, output_elements{};
  int rows{};
  static constexpr TapPackSlice from(int m, int h, int first) noexcept {
    if (m <= 0 || h <= 0 || first < 0 || first > m) return {};
    const size_t in = static_cast<size_t>(first) * static_cast<size_t>(h);
    return {in, 5U * in, m - first};
  }
};

// Always retire the stream, even when enqueue fails: caller-owned storage can
// also be the source of an earlier H2D on the same stream.
template<class Copy, class Retire>
inline bool read_ids(std::span<int32_t> out, int32_t* pinned, uint32_t vocab,
                     Copy copy, Retire retire) {
  if (out.empty() || out.size() > 16 || !vocab) return false;
  auto* dst = pinned ? pinned : out.data();
  const bool enqueued = copy(dst, out.size_bytes());
  const bool retired = retire();
  if (!enqueued || !retired || std::any_of(dst, dst + out.size(), [&](int32_t id) {
        return id < 0 || static_cast<uint32_t>(id) >= vocab;
      })) return false;
  if (dst != out.data()) std::copy_n(dst, out.size(), out.data());
  return true;
}

// Existing on-disk schema: [i32 V, i32 rows, rows*V native f32]. Publish
// the extended row count only after the complete payload has been flushed.
inline bool append_logits(const char* path, int32_t vocab, int32_t previous_rows,
                          int32_t new_rows, std::span<const float> payload) {
  if (!path || !*path || vocab <= 0 || previous_rows < 0 || new_rows <= 0 ||
      new_rows > INT32_MAX - previous_rows ||
      uint64_t(vocab) * uint64_t(new_rows) != payload.size()) return false;
  const auto offset = uint64_t(previous_rows) * uint64_t(vocab) * sizeof(float);
  if (offset > uint64_t(std::numeric_limits<long>::max()) - 2 * sizeof(int32_t)) return false;
  auto* f = std::fopen(path, previous_rows ? "r+b" : "wb");
  if (!f) return false;
  int32_t header[]{vocab, 0};
  bool ok;
  if (previous_rows) {
    ok = std::fread(header, sizeof(int32_t), 2, f) == 2 &&
         header[0] == vocab && header[1] == previous_rows &&
         std::fseek(f, 0, SEEK_END) == 0 &&
         std::ftell(f) == static_cast<long>(sizeof(header) + offset);
  } else {
    ok = std::fwrite(header, sizeof(int32_t), 2, f) == 2;
  }
  header[1] = previous_rows + new_rows;
  ok = ok && std::fwrite(payload.data(), sizeof(float), payload.size(), f) == payload.size() &&
       std::fflush(f) == 0 && std::fseek(f, 0, SEEK_SET) == 0 &&
       std::fwrite(header, sizeof(int32_t), 2, f) == 2;
  return std::fclose(f) == 0 && ok;
}
}  // namespace strata::glimmer::generation_integrity
