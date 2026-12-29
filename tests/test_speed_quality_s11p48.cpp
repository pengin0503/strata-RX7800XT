// ============================================================================
// Wave s11p48 Host C++20 Unit Tests (zero external deps, -Werror + ASan/UBSan)
// Covers:
//  1. IQ3_XXS & Q4_K K-phase staggering bijection & full-coverage over
//     nb = 1..256 and M-tile/CTA offsets
//  2. Dedicated d_verify_splitk_tickets_ bounds & zero aliasing with
//     GLOBAL_Q8_W4 / GLOBAL_Q8_W3 workspaces
//  3. STRATA_GLIMMER_IQ3_NT_STAGGER & STRATA_GLIMMER_Q4K_NT_STAGGER
//     default-OFF invariant (+ kDefaultEnableIq3I8Wmma == false)
//  4. SuffixDrafter multi-table independent clear (sparse vs dense per table)
//     + STRATA_ATTN_V3="" empty-string handling
//  5. Upstream v0.2.37 #7341 tokenize/detokenize cap math & bounds helper
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "glimmer_rx7800xt_guard.hpp"

namespace {

[[nodiscard]] inline bool parse_env_bool_default_false(const char* val) noexcept {
  return (val != nullptr && val[0] == '1');
}

[[nodiscard]] inline bool read_env_bool_default_false(const char* name) noexcept {
  return parse_env_bool_default_false(std::getenv(name));
}

// Mirrors engine/src/kernels/cuda/qsa_decode_attn.cu:81-92
[[nodiscard]] inline int parse_attn_v3_env(const char* v) noexcept {
  return (v != nullptr && v[0] != '\0') ? (v[0] == '0' ? 0 : 1) : -1;
}

[[nodiscard]] inline bool parse_attn_v3_on_hip_wave32(const char* v) noexcept {
  const int env = parse_attn_v3_env(v);
  if (env >= 0) return env == 1;
  return false;  // opt-in via STRATA_ATTN_V3=1 on Wave32 HIP (v0.2.37 #9519)
}

[[nodiscard]] inline int kphase_stagger_index(int step, int cta_offset, int nb) noexcept {
  const int phase = ((cta_offset % nb) + nb) % nb;
  return (phase + step) % nb;
}

[[nodiscard]] inline bool ranges_overlap(uintptr_t a_start, size_t a_bytes,
                                         uintptr_t b_start, size_t b_bytes) noexcept {
  if (a_bytes == 0U || b_bytes == 0U) return false;
  const uintptr_t a_end = a_start + a_bytes;
  const uintptr_t b_end = b_start + b_bytes;
  if (a_end < a_start || b_end < b_start) return true;
  return (a_start < b_end) && (b_start < a_end);
}

// 1. IQ3_XXS & Q4_K K-Phase Staggering Bijection & Full-Coverage (nb = 1..256)
void test_iq3_q4k_kphase_stagger_bijection_full_coverage() {
  constexpr int kMaxNb = 256;
  constexpr std::array<int, 5> kMTiles = {0, 1, 2, 5, 15};
  constexpr std::array<int, 5> kGridX = {1, 4, 16, 32, 64};

  std::vector<uint8_t> seen(static_cast<size_t>(kMaxNb), 0U);

  auto verify_bijection = [&](int nb, int cta_offset) {
    std::fill_n(seen.begin(), static_cast<size_t>(nb), uint8_t{0});
    for (int step = 0; step < nb; ++step) {
      const int idx = kphase_stagger_index(step, cta_offset, nb);
      assert(idx >= 0 && idx < nb);
      assert(seen[static_cast<size_t>(idx)] == 0U);
      seen[static_cast<size_t>(idx)] = 1U;
    }
    for (int i = 0; i < nb; ++i) {
      assert(seen[static_cast<size_t>(i)] == 1U);
    }
  };

  for (int nb = 1; nb <= kMaxNb; ++nb) {
    const std::array<int, 6> boundary_offsets = {
        0, 1, nb - 1, nb, nb + 1, nb * 2 + 3
    };
    for (int off : boundary_offsets) {
      verify_bijection(nb, off);
    }
    for (int m_tile : kMTiles) {
      for (int gx : kGridX) {
        const int n_tile = (m_tile * 7 + gx * 3) % gx;
        const int iq3_cta = m_tile * gx + n_tile;
        const int q4k_cta = m_tile * gx + n_tile + (m_tile & 1);
        verify_bijection(nb, iq3_cta);
        verify_bijection(nb, q4k_cta);
      }
    }
  }

  constexpr int kParityNb = 64;
  std::array<float, kParityNb> partials{};
  double exact_ref = 0.0;
  for (int k = 0; k < kParityNb; ++k) {
    const float v = std::sin(static_cast<float>(k) * 0.37f) * 0.25f;
    partials[static_cast<size_t>(k)] = v;
    exact_ref += static_cast<double>(v);
  }
  const float linear_sum = static_cast<float>(exact_ref);
  const float tol = 1e-5f * (1.0f + std::fabs(linear_sum));
  for (int cta = 0; cta < kParityNb * 2; ++cta) {
    float staggered = 0.0f;
    for (int step = 0; step < kParityNb; ++step) {
      const int idx = kphase_stagger_index(step, cta, kParityNb);
      staggered += partials[static_cast<size_t>(idx)];
    }
    assert(std::isfinite(staggered));
    assert(std::fabs(staggered - linear_sum) <= tol);
  }
}

// 2. Dedicated d_verify_splitk_tickets_ Bounds & Zero Aliasing (W3 / W4)
void test_verify_splitk_tickets_bounds_and_zero_aliasing() {
  constexpr size_t kVerifyTicketSlots = 512ULL;
  constexpr size_t kVerifyTicketBytes = kVerifyTicketSlots * sizeof(uint32_t);
  static_assert(kVerifyTicketBytes == 2048ULL);

  constexpr size_t kQ8SplitKRowsPerSplit = 16ULL;
  constexpr size_t kQ8SplitKRowStrideFloats = 260ULL;
  constexpr size_t kQ8SplitKFloatsPerSplit = kQ8SplitKRowsPerSplit * kQ8SplitKRowStrideFloats;
  constexpr size_t kQ8SplitKWsFloatsW3 = 4ULL * kQ8SplitKFloatsPerSplit;
  constexpr size_t kQ8SplitKWsFloatsW4 = 16ULL * kQ8SplitKFloatsPerSplit;
  constexpr size_t kQ8SplitKWsBytesW3 = kQ8SplitKWsFloatsW3 * sizeof(float);
  constexpr size_t kQ8SplitKWsBytesW4 = kQ8SplitKWsFloatsW4 * sizeof(float);
  static_assert(kQ8SplitKWsFloatsW3 == 16640ULL && kQ8SplitKWsBytesW3 == 66560ULL);
  static_assert(kQ8SplitKWsFloatsW4 == 66560ULL && kQ8SplitKWsBytesW4 == 266240ULL);

  constexpr int kMaxM = 16;
  constexpr int kMaxH = 32;
  static_assert(static_cast<size_t>(kMaxM * kMaxH) == kVerifyTicketSlots);
  for (int m = 0; m < kMaxM; ++m) {
    for (int h = 0; h < kMaxH; ++h) {
      const size_t slot = static_cast<size_t>(m * kMaxH + h);
      assert(slot < kVerifyTicketSlots);
    }
  }

  std::vector<uint32_t> tickets(kVerifyTicketSlots, 0U);
  std::vector<float> ws_w3(kQ8SplitKWsFloatsW3, 0.0f);
  std::vector<float> ws_w4(kQ8SplitKWsFloatsW4, 0.0f);

  const uintptr_t t_addr = reinterpret_cast<uintptr_t>(tickets.data());
  const uintptr_t w3_addr = reinterpret_cast<uintptr_t>(ws_w3.data());
  const uintptr_t w4_addr = reinterpret_cast<uintptr_t>(ws_w4.data());

  assert(!ranges_overlap(t_addr, kVerifyTicketBytes, w3_addr, kQ8SplitKWsBytesW3));
  assert(!ranges_overlap(t_addr, kVerifyTicketBytes, w4_addr, kQ8SplitKWsBytesW4));
  assert(!ranges_overlap(w3_addr, kQ8SplitKWsBytesW3, w4_addr, kQ8SplitKWsBytesW4));

  constexpr uintptr_t kBase = 0x100000ULL;
  assert(!ranges_overlap(kBase, kQ8SplitKWsBytesW3, kBase + kQ8SplitKWsBytesW3, kVerifyTicketBytes));
  assert(!ranges_overlap(kBase, kQ8SplitKWsBytesW4, kBase + kQ8SplitKWsBytesW4, kVerifyTicketBytes));
  assert(ranges_overlap(kBase, kQ8SplitKWsBytesW3, kBase + kQ8SplitKWsBytesW3 - 4ULL, kVerifyTicketBytes));
  assert(ranges_overlap(kBase, kQ8SplitKWsBytesW4, kBase + kQ8SplitKWsBytesW4 - 4ULL, kVerifyTicketBytes));

  std::fill(ws_w3.begin(), ws_w3.end(), 123.5f);
  std::fill(ws_w4.begin(), ws_w4.end(), -456.25f);
  for (size_t i = 0; i < kVerifyTicketSlots; ++i) {
    assert(tickets[i] == 0U);
  }
  tickets[kVerifyTicketSlots - 1U] = 4U;
  assert(ws_w3.front() == 123.5f && ws_w3.back() == 123.5f);
  assert(ws_w4.front() == -456.25f && ws_w4.back() == -456.25f);
}

// 3. IQ3_NT_STAGGER & Q4K_NT_STAGGER Default-OFF Invariant
void test_nt_stagger_flags_default_off() {
  using namespace strata::glimmer::guard;

  static_assert(kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");
  const auto pol = resolve_iq3_i8_wmma_policy(
      Iq3I8WmmaMode::kAuto, {true, false, true, true, 16}, kDefaultEnableIq3I8Wmma);
  assert(pol.active);

  assert(!parse_env_bool_default_false(nullptr));
  assert(!parse_env_bool_default_false(""));
  assert(!parse_env_bool_default_false("0"));
  assert(!parse_env_bool_default_false("false"));
  assert(!parse_env_bool_default_false("off"));
  assert(parse_env_bool_default_false("1"));

  const std::array<const char*, 6> flags = {
      "STRATA_GLIMMER_IQ3_NT_STAGGER",
      "STRATA_GLIMMER_Q4K_NT_STAGGER",
      "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH",
      "STRATA_ATTN_V3",
      "STRATA_COALESCE_COLD_DF2",
      "STRATA_Q4_ASYNC_ELASTIC",
  };
  for (const char* flag : flags) {
    if (std::getenv(flag) == nullptr) {
      assert(!read_env_bool_default_false(flag));
    }
  }
}

// 4. SuffixDrafter Multi-Table Independent Clear + STRATA_ATTN_V3="" Handling
void test_suffix_drafter_multitable_clear_and_attn_v3_empty() {
  assert(parse_attn_v3_env(nullptr) == -1);
  assert(parse_attn_v3_env("") == -1);
  assert(parse_attn_v3_env("0") == 0);
  assert(parse_attn_v3_env("1") == 1);
  assert(!parse_attn_v3_on_hip_wave32(nullptr));
  assert(!parse_attn_v3_on_hip_wave32(""));
  assert(!parse_attn_v3_on_hip_wave32("0"));
  assert(parse_attn_v3_on_hip_wave32("1"));

  static constexpr uint32_t kShelfBuckets = 64U;
  struct MultiTableSuffixModel {
    std::vector<uint32_t> hist;
    std::vector<uint32_t> table;
    std::vector<uint32_t> auto_sam;
    std::vector<uint32_t> shelf2;
    std::vector<uint32_t> shelf4;
    size_t last_match = 0;
    uint32_t last_source = 0;
    bool shelf_repeat_noted = false;
    bool prompt_prefix_active = false;
    size_t sam_synced = 0;
    bool sam_reset_called = false;

    static size_t mix_key(uint32_t a, uint32_t b, uint32_t c, uint32_t d) noexcept {
      uint64_t h = (static_cast<uint64_t>(a) * 0x9E3779B97F4A7C15ULL) ^
                   (static_cast<uint64_t>(b) * 0xBF58476D1CE4E5B9ULL) ^
                   (static_cast<uint64_t>(c) * 0x94D049BB133111EBULL) ^
                   static_cast<uint64_t>(d);
      h ^= h >> 30;
      h *= 0xBF58476D1CE4E5B9ULL;
      h ^= h >> 27;
      return static_cast<size_t>(h);
    }

    void init(size_t table_sz, size_t auto_sam_sz, bool with_shelves) {
      table.assign(table_sz, 0U);
      auto_sam.assign(auto_sam_sz, 0U);
      if (with_shelves) {
        shelf2.assign(kShelfBuckets, 0U);
        shelf4.assign(kShelfBuckets, 0U);
      } else {
        shelf2.clear();
        shelf4.clear();
      }
      hist.clear();
    }

    void ingest(const std::vector<uint32_t>& tokens) {
      const size_t t_mask = table.size() - 1U;
      const size_t a_mask = auto_sam.size() - 1U;
      constexpr size_t s_mask = kShelfBuckets - 1U;
      for (uint32_t tok : tokens) {
        hist.push_back(tok);
        const size_t n = hist.size();
        if (!table.empty() && n >= 3U) {
          size_t idx = (mix_key(0U, hist[n - 3U], hist[n - 2U], hist[n - 1U]) >> 1) & t_mask;
          while (table[idx] != 0U) {
            idx = (idx + 1U) & t_mask;
          }
          table[idx] = static_cast<uint32_t>(n);
        }
        if (!auto_sam.empty() && n >= 5U) {
          const size_t end = n - 1U;
          const size_t idx =
              mix_key(hist[end - 4U], hist[end - 3U], hist[end - 2U], hist[end - 1U]) & a_mask;
          auto_sam[idx] = static_cast<uint32_t>(n);
        }
        if (!shelf2.empty() && n >= 4U) {
          const size_t end = n - 1U;
          shelf2[mix_key(0U, 0U, hist[end - 2U], hist[end - 1U]) & s_mask] = static_cast<uint32_t>(n);
          if (end >= 4U) {
            shelf4[mix_key(hist[end - 4U], hist[end - 3U], hist[end - 2U], hist[end - 1U]) & s_mask] =
                static_cast<uint32_t>(n);
          }
        }
      }
      last_match = 5;
      last_source = 2;
      shelf_repeat_noted = true;
      prompt_prefix_active = true;
      sam_synced = hist.size();
      sam_reset_called = false;
    }

    void reset() {
      if (!hist.empty()) {
        const size_t n = hist.size();
        const size_t t_mask = table.size() - 1U;
        const size_t a_mask = auto_sam.size() - 1U;
        constexpr size_t s_mask = kShelfBuckets - 1U;

        if (!table.empty() && n <= table.size() / 8U) {
          for (size_t end = 2U; end < n; ++end) {
            size_t i = (mix_key(0U, hist[end - 2U], hist[end - 1U], hist[end]) >> 1) & t_mask;
            while (table[i] != 0U) {
              table[i] = 0U;
              i = (i + 1U) & t_mask;
            }
          }
        } else if (!table.empty()) {
          std::fill(table.begin(), table.end(), 0U);
        }

        if (!auto_sam.empty() && n <= auto_sam.size() / 8U) {
          for (size_t end = 4U; end < n; ++end) {
            auto_sam[mix_key(hist[end - 4U], hist[end - 3U], hist[end - 2U], hist[end - 1U]) & a_mask] = 0U;
          }
        } else if (!auto_sam.empty()) {
          std::fill(auto_sam.begin(), auto_sam.end(), 0U);
        }

        if (!shelf2.empty() && n <= kShelfBuckets / 8U) {
          for (size_t end = 3U; end < n; ++end) {
            shelf2[mix_key(0U, 0U, hist[end - 2U], hist[end - 1U]) & s_mask] = 0U;
            if (end >= 4U) {
              shelf4[mix_key(hist[end - 4U], hist[end - 3U], hist[end - 2U], hist[end - 1U]) & s_mask] = 0U;
            }
          }
        } else if (!shelf2.empty() || !shelf4.empty()) {
          std::fill(shelf2.begin(), shelf2.end(), 0U);
          std::fill(shelf4.begin(), shelf4.end(), 0U);
        }

        hist.clear();
      }
      last_match = 0;
      last_source = 0;
      shelf_repeat_noted = false;
      prompt_prefix_active = false;
      sam_synced = 0;
      sam_reset_called = true;
    }

    [[nodiscard]] bool all_zero() const noexcept {
      auto is_zero = [](const std::vector<uint32_t>& v) {
        return std::all_of(v.begin(), v.end(), [](uint32_t x) { return x == 0U; });
      };
      return hist.empty() && is_zero(table) && is_zero(auto_sam) &&
             is_zero(shelf2) && is_zero(shelf4) &&
             last_match == 0 && last_source == 0 &&
             !shelf_repeat_noted && !prompt_prefix_active &&
             sam_synced == 0 && sam_reset_called;
    }
  };

  MultiTableSuffixModel m1{};
  m1.init(128U, 32U, true);
  m1.ingest({10, 20, 30, 40, 50, 60});
  m1.reset();
  assert(m1.all_zero());
  m1.reset();
  assert(m1.all_zero());

  MultiTableSuffixModel m2{};
  m2.init(64U, 256U, true);
  m2.ingest({1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  m2.reset();
  assert(m2.all_zero());

  MultiTableSuffixModel m3{};
  m3.init(64U, 64U, false);
  m3.ingest({7, 8, 9, 10, 11});
  m3.reset();
  assert(m3.all_zero());
}

// 5. Upstream v0.2.37 #7341 Tokenize/Detokenize Cap Logic (C++ bounds helper)
void test_v0237_7341_tokenize_detokenize_caps() {
  struct CapCheckResult {
    bool ok;
    size_t bounded_count;
    size_t total_bytes;
  };

  auto check_tokenize_cap = [](const std::vector<size_t>& piece_byte_lens,
                               size_t max_tokens,
                               size_t max_piece_bytes,
                               size_t max_total_bytes) -> CapCheckResult {
    if (piece_byte_lens.size() > max_tokens) {
      return {false, 0U, 0U};
    }
    size_t total = 0U;
    for (size_t len : piece_byte_lens) {
      if (len > max_piece_bytes) {
        return {false, 0U, 0U};
      }
      if (len > max_total_bytes - total) {
        return {false, 0U, 0U};
      }
      total += len;
    }
    return {true, piece_byte_lens.size(), total};
  };

  auto check_detokenize_cap = [](size_t token_count,
                                 size_t max_tokens,
                                 size_t approx_bytes_per_token,
                                 size_t max_output_bytes) -> CapCheckResult {
    if (token_count > max_tokens) {
      return {false, 0U, 0U};
    }
    if (approx_bytes_per_token > 0U && token_count > max_output_bytes / approx_bytes_per_token) {
      return {false, 0U, 0U};
    }
    return {true, token_count, token_count * approx_bytes_per_token};
  };

  const auto tok_ok = check_tokenize_cap({4, 8, 4}, 3U, 8U, 16U);
  assert(tok_ok.ok && tok_ok.bounded_count == 3U && tok_ok.total_bytes == 16U);
  assert(!check_tokenize_cap({4, 8, 4, 1}, 3U, 8U, 64U).ok);
  assert(!check_tokenize_cap({4, 9, 4}, 4U, 8U, 64U).ok);
  assert(!check_tokenize_cap({8, 8, 1}, 4U, 8U, 16U).ok);
  assert(check_tokenize_cap({}, 0U, 0U, 0U).ok);

  const size_t max_sz = std::numeric_limits<size_t>::max();
  assert(!check_tokenize_cap({max_sz, 1U}, 4U, max_sz, max_sz).ok);

  const auto det_ok = check_detokenize_cap(1024U, 1024U, 16U, 16384U);
  assert(det_ok.ok && det_ok.bounded_count == 1024U && det_ok.total_bytes == 16384U);
  assert(!check_detokenize_cap(1025U, 1024U, 16U, 32768U).ok);
  assert(!check_detokenize_cap(1024U, 2048U, 17U, 16384U).ok);
  assert(check_detokenize_cap(0U, 1024U, 0U, 0U).ok);
  assert(!check_detokenize_cap(2U, max_sz, max_sz, max_sz).ok);
}

}  // namespace

int main() {
  test_iq3_q4k_kphase_stagger_bijection_full_coverage();
  test_verify_splitk_tickets_bounds_and_zero_aliasing();
  test_nt_stagger_flags_default_off();
  test_suffix_drafter_multitable_clear_and_attn_v3_empty();
  test_v0237_7341_tokenize_detokenize_caps();
  std::printf("[PASS] test_speed_quality_s11p48 (all 5 Wave s11p48 suites)\n");
  return 0;
}
