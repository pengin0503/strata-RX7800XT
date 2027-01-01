#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <span>

namespace strata::glimmer::generation_integrity {

// The pending output token occupies logical context, but is not yet a KV
// input. Distinguish that capacity from the physical verify allocation.
constexpr uint32_t generation_limit(size_t prompt, uint32_t capacity,
                                    uint32_t requested) noexcept {
  return prompt < capacity ? std::min(requested, capacity - static_cast<uint32_t>(prompt)) : 0U;
}

// Keep the existing amortized grow schedule; retry the exact necessary size
// when the enlarged slab cannot fit. Geometry, not a fixed reserve, is the bound.
constexpr uint32_t growth_capacity(uint32_t current, uint32_t needed,
                                   uint32_t maximum) noexcept {
  if (needed > maximum) return 0;
  if (current >= needed) return current;
  uint32_t cap = std::max(current, 1U);
  while (cap < needed) {
    const uint32_t step = std::min(cap, 65536U);
    cap += std::min(step, maximum - cap);
  }
  return cap;
}
template<class Grow>
bool ensure_capacity(uint32_t current, uint32_t needed, uint32_t maximum, Grow grow) {
  if (needed > maximum) return false;
  if (needed <= current) return true;
  const auto preferred = growth_capacity(current, needed, maximum);
  return grow(preferred) || (preferred != needed && grow(needed));
}

// Preserve supported 16/8-row verify shapes. At the physical context tail
// use the narrower existing shape, then ordinary AR, not an unmeasured width.
constexpr int verify_width(int preferred, size_t available_rows, size_t remaining_outputs) noexcept {
  const auto room = std::min(available_rows, remaining_outputs);
  if (preferred >= 2 && static_cast<size_t>(preferred) <= room) return preferred;
  if (preferred >= 8 && room >= 8) return 8;
  return 0;
}

// Never publish a partially submitted tap copy; retire already-enqueued
// work before the caller attempts to reuse the source or destination.
template<class Copy, class Retire>
bool copy_rows(size_t count, Copy copy, Retire retire) {
  for (size_t i=0; i<count; ++i) {
    if (!copy(i)) {
      (void)retire();
      return false;
    }
  }
  return true;
}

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
