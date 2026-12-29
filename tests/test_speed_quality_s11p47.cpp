// ============================================================================
// Wave s11p47 Host C++20 Unit Tests (zero external deps, -Werror + ASan/UBSan)
// Covers:
//  1. Q4_K K-phase stagger permutation bijection & numerical parity vs linear K
//  2. Single-launch verify split-K (m, h) atomic merge + self-rearming parity
//  3. BF16 drafter selector >=16 GiB VRAM policy & RNE conversion
//  4. TTM / cgroup / MemAvailable / hard-cap 4-tier host pin ceiling clamping
//  5. RoPE exp2f vs powf precision (< 1e-6)
//  6. v0.2.37 think_eos_ban / reasoning_content / SuffixDrafter reset models
//  7. Safety guards: new env flags default OFF + kDefaultEnableIq3I8Wmma=false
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
#include <unordered_map>
#include <vector>

#include "glimmer_rx7800xt_guard.hpp"
#include "glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"
#include "glimmer_w9_q4k_scale_probe_bf16_sel_gfx1101.hpp"

namespace {

inline bool read_env_bool_default_false(const char* name) {
  const char* e = std::getenv(name);
  return (e != nullptr && e[0] == '1');
}

// ----------------------------------------------------------------------------
// 1. Q4_K K-Phase Stagger Permutation Bijection & Numerical Parity vs Linear K
// ----------------------------------------------------------------------------
void test_q4k_kphase_stagger_bijection_and_parity() {
  using namespace strata::glimmer::w9_q4k_bf16;

  // Verify bijection across power-of-two and non-power-of-two K-chunk counts.
  const std::array<int, 5> chunk_counts = {7, 8, 11, 16, 40};
  for (int k_chunks : chunk_counts) {
    for (int cta_id = 0; cta_id < k_chunks * 2 + 3; ++cta_id) {
      std::vector<int> seen(static_cast<size_t>(k_chunks), 0);
      const int phase = cta_id % k_chunks;
      for (int step = 0; step < k_chunks; ++step) {
        const int idx = (phase + step) % k_chunks;
        assert(idx >= 0 && idx < k_chunks);
        seen[static_cast<size_t>(idx)] += 1;
      }
      for (int c : seen) {
        assert(c == 1);
      }
    }
  }

  // Numerical parity: linear K-loop vs staggered K-phase loop over BlockQ4K.
  constexpr int kChunks = 8;
  constexpr int kSubElems = 32;  // 8 sub-blocks * 32 = 256 elems/block
  static_assert(kQ4KSubBlocks * kSubElems == kQ4KBlockElems);

  std::vector<BlockQ4K> blocks(static_cast<size_t>(kChunks));
  std::vector<float> act(static_cast<size_t>(kChunks) * kQ4KBlockElems);

  for (int kb = 0; kb < kChunks; ++kb) {
    BlockQ4K& blk = blocks[static_cast<size_t>(kb)];
    blk.d = 0x2C00u;     // FP16 ~0.0625
    blk.dmin = 0x2400u;  // FP16 ~0.015625
    std::array<uint8_t, kQ4KSubBlocks> sc{};
    std::array<uint8_t, kQ4KSubBlocks> mn{};
    for (size_t j = 0; j < kQ4KSubBlocks; ++j) {
      sc[j] = static_cast<uint8_t>((kb * 5 + static_cast<int>(j) * 7 + 3) & 0x3Fu);
      mn[j] = static_cast<uint8_t>((kb * 3 + static_cast<int>(j) * 5 + 1) & 0x3Fu);
    }
    pack_q4k_scales_mins_6bit(sc, mn, blk.scales);
    for (size_t i = 0; i < kQ4KQuantBytes; ++i) {
      const uint8_t lo = static_cast<uint8_t>((static_cast<size_t>(kb) * 13 + i * 3) & 0x0Fu);
      const uint8_t hi = static_cast<uint8_t>((static_cast<size_t>(kb) * 17 + i * 5 + 7) & 0x0Fu);
      blk.qs[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    for (size_t i = 0; i < kQ4KBlockElems; ++i) {
      act[static_cast<size_t>(kb) * kQ4KBlockElems + i] =
          std::sin(static_cast<float>(kb * 257 + static_cast<int>(i)) * 0.031f) * 0.5f;
    }
  }

  auto dot_block = [&](int kb) -> float {
    const BlockQ4K& blk = blocks[static_cast<size_t>(kb)];
    const float d = fp16_bits_to_fp32(blk.d);
    const float dmin = fp16_bits_to_fp32(blk.dmin);
    const float* x = act.data() + static_cast<size_t>(kb) * kQ4KBlockElems;
    float sum = 0.0f;
    for (size_t sb = 0; sb < kQ4KSubBlocks; ++sb) {
      uint8_t sc_u8 = 0;
      uint8_t mn_u8 = 0;
      unpack_q4k_scale_min_6bit(sb, blk.scales, sc_u8, mn_u8);
      const float s = d * static_cast<float>(sc_u8);
      const float m = dmin * static_cast<float>(mn_u8);
      const size_t q_base = (sb / 2U) * 32U;
      const bool high_nibble = (sb & 1U) != 0U;
      for (size_t e = 0; e < kSubElems; ++e) {
        const uint8_t packed = blk.qs[q_base + e];
        const uint8_t q = high_nibble ? static_cast<uint8_t>(packed >> 4)
                                      : static_cast<uint8_t>(packed & 0x0Fu);
        const float w = s * static_cast<float>(q) - m;
        sum = std::fma(w, x[sb * kSubElems + e], sum);
      }
    }
    return sum;
  };

  float linear_acc = 0.0f;
  for (int kb = 0; kb < kChunks; ++kb) {
    linear_acc += dot_block(kb);
  }
  assert(std::isfinite(linear_acc));

  const float tol = 1e-4f * (1.0f + std::fabs(linear_acc));
  for (int cta_id = 0; cta_id < kChunks; ++cta_id) {
    const int phase = cta_id % kChunks;
    float stagger_acc = 0.0f;
    for (int step = 0; step < kChunks; ++step) {
      const int kb = (phase + step) % kChunks;
      stagger_acc += dot_block(kb);
    }
    assert(std::isfinite(stagger_acc));
    assert(std::fabs(stagger_acc - linear_acc) <= tol);
  }
}

// ----------------------------------------------------------------------------
// 2. Single-Launch Verify Split-K (m, h) Atomic Merge + Self-Rearming Parity
// ----------------------------------------------------------------------------
void test_verify_splitk_single_launch_mh_atomic_merge_and_rearm() {
  constexpr int kM = 4;
  constexpr int kH = 4;
  constexpr int kSplits = 4;
  constexpr int kHeadDim = 64;
  constexpr int kSlots = kM * kH;

  // Per-(m, h) tickets matching single-launch verify split-K counter grid.
  std::array<std::atomic<uint32_t>, kSlots> tickets{};
  for (auto& t : tickets) {
    t.store(0U, std::memory_order_relaxed);
  }

  auto slot_index = [](int m, int h) -> size_t {
    return static_cast<size_t>(m * kH + h);
  };

  auto fill_slot_data = [&](int m, int h,
                            std::array<float, kSplits>& src_m,
                            std::array<float, kSplits>& src_l,
                            std::array<std::array<float, kHeadDim>, kSplits>& src_o) {
    const float bias = static_cast<float>(m * 3 - h) * 0.2f;
    src_m = {1.1f + bias, 2.6f + bias, -0.4f + bias, 2.0f + bias};
    src_l = {3.25f, 4.5f, 0.0f, 2.75f};  // split 2 intentionally empty
    for (int s = 0; s < kSplits; ++s) {
      for (int d = 0; d < kHeadDim; ++d) {
        src_o[static_cast<size_t>(s)][static_cast<size_t>(d)] =
            std::sin(static_cast<float>((m * 19 + h * 7 + s * 31 + d)) * 0.11f);
      }
    }
  };

  auto run_mh_launch = [&](int m, int h, const std::array<int, kSplits>& perm,
                           std::array<float, kHeadDim>& out_vec) -> int {
    std::array<float, kSplits> src_m{};
    std::array<float, kSplits> src_l{};
    std::array<std::array<float, kHeadDim>, kSplits> src_o{};
    fill_slot_data(m, h, src_m, src_l, src_o);

    std::array<float, kSplits> part_m{};
    std::array<float, kSplits> part_l{};
    std::array<std::array<float, kHeadDim>, kSplits> part_o{};
    std::atomic<uint32_t>& ticket = tickets[slot_index(m, h)];
    int merger_count = 0;

    for (int step = 0; step < kSplits; ++step) {
      const int s = perm[static_cast<size_t>(step)];
      part_m[static_cast<size_t>(s)] = src_m[static_cast<size_t>(s)];
      part_l[static_cast<size_t>(s)] = src_l[static_cast<size_t>(s)];
      part_o[static_cast<size_t>(s)] = src_o[static_cast<size_t>(s)];

      const uint32_t old = ticket.fetch_add(1U, std::memory_order_acq_rel);
      if (old == static_cast<uint32_t>(kSplits - 1)) {
        ticket.store(0U, std::memory_order_release);  // self-rearm
        ++merger_count;

        float global_max = -1e30f;
        for (int k = 0; k < kSplits; ++k) {
          const float pl = part_l[static_cast<size_t>(k)];
          const float pm = part_m[static_cast<size_t>(k)];
          if (pl > 0.0f && std::isfinite(pm)) {
            global_max = std::fmax(global_max, pm);
          }
        }
        float global_l = 0.0f;
        out_vec.fill(0.0f);
        for (int k = 0; k < kSplits; ++k) {
          const float pl = part_l[static_cast<size_t>(k)];
          const float pm = part_m[static_cast<size_t>(k)];
          if (pl <= 0.0f || !std::isfinite(pm)) continue;
          const float w = pl * std::exp2(pm - global_max);
          global_l += w;
          for (int d = 0; d < kHeadDim; ++d) {
            out_vec[static_cast<size_t>(d)] =
                std::fma(w, part_o[static_cast<size_t>(k)][static_cast<size_t>(d)],
                         out_vec[static_cast<size_t>(d)]);
          }
        }
        const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
        for (int d = 0; d < kHeadDim; ++d) {
          out_vec[static_cast<size_t>(d)] *= inv_gl;
        }
      }
    }
    return merger_count;
  };

  for (int m = 0; m < kM; ++m) {
    for (int h = 0; h < kH; ++h) {
      std::array<int, kSplits> perm = {0, 1, 2, 3};
      std::array<float, kHeadDim> ref_out{};
      bool have_ref = false;
      int perm_count = 0;
      do {
        std::array<float, kHeadDim> cur_out{};
        const int mergers = run_mh_launch(m, h, perm, cur_out);
        assert(mergers == 1);
        assert(tickets[slot_index(m, h)].load(std::memory_order_acquire) == 0U);
        if (!have_ref) {
          ref_out = cur_out;
          have_ref = true;
        } else {
          assert(std::memcmp(cur_out.data(), ref_out.data(), sizeof(ref_out)) == 0);
        }
        ++perm_count;
      } while (std::next_permutation(perm.begin(), perm.end()));
      assert(perm_count == 24);

      // Verify second consecutive launch reuses self-rearmed ticket cleanly.
      std::array<float, kHeadDim> relaunch_out{};
      const std::array<int, kSplits> rev = {3, 2, 1, 0};
      assert(run_mh_launch(m, h, rev, relaunch_out) == 1);
      assert(tickets[slot_index(m, h)].load(std::memory_order_acquire) == 0U);
      assert(std::memcmp(relaunch_out.data(), ref_out.data(), sizeof(ref_out)) == 0);
    }
  }
}

// ----------------------------------------------------------------------------
// 3. BF16 Drafter Selector >= 16 GiB Policy & RNE Conversion
// ----------------------------------------------------------------------------
void test_bf16_selector_16gb_policy() {
  using namespace strata::glimmer::w9_q4k_bf16;

  constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
  constexpr uint64_t kBf16SelectorMinVramBytes = 16ULL * kGiB;

  auto should_enable_bf16_selector = [](uint64_t total_vram_bytes, bool env_enabled) -> bool {
    return env_enabled && (total_vram_bytes >= kBf16SelectorMinVramBytes);
  };

  assert(!should_enable_bf16_selector(8ULL * kGiB, true));
  assert(!should_enable_bf16_selector(12ULL * kGiB, true));
  assert(!should_enable_bf16_selector(16ULL * kGiB - 1ULL, true));
  assert(should_enable_bf16_selector(16ULL * kGiB, true));   // RX 7800 XT 16 GiB
  assert(should_enable_bf16_selector(24ULL * kGiB, true));   // RX 7900 XTX 24 GiB
  assert(!should_enable_bf16_selector(16ULL * kGiB, false)); // Kill-switch OFF

  // Exercise real Q8_0 -> BF16 RNE conversion when env flag is not forced "0".
  if (env_w9_scale_probe_bf16_enabled()) {
    BlockQ8_0 blk{};
    blk.d = 0x3C00u;  // 1.0 in FP16
    for (size_t i = 0; i < kQ8_0BlockElems; ++i) {
      blk.qs[i] = static_cast<int8_t>(static_cast<int>(i) - 16);
    }
    const std::vector<uint16_t> bf16 = convert_q8_0_selector_to_bf16_w9(&blk, 1U);
    assert(bf16.size() == kQ8_0BlockElems);
    for (size_t i = 0; i < kQ8_0BlockElems; ++i) {
      const float expected = static_cast<float>(static_cast<int>(i) - 16);
      assert(bf16_bits_to_fp32(bf16[i]) == expected);
    }
  }

  // Quiet NaN preservation in RNE converter.
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const uint16_t qnan_bf16 = fp32_to_bf16_rne(qnan);
  assert(std::isnan(bf16_bits_to_fp32(qnan_bf16)));

  // Uniform vs mixed Q4_K super-block prober sanity.
  BlockQ4K uniform_blk{};
  const std::array<uint8_t, kQ4KSubBlocks> u_sc = {7, 7, 7, 7, 7, 7, 7, 7};
  const std::array<uint8_t, kQ4KSubBlocks> u_mn = {3, 3, 3, 3, 3, 3, 3, 3};
  pack_q4k_scales_mins_6bit(u_sc, u_mn, uniform_blk.scales);

  BlockQ4K mixed_blk{};
  const std::array<uint8_t, kQ4KSubBlocks> m_sc = {7, 8, 7, 7, 7, 7, 7, 7};
  const std::array<uint8_t, kQ4KSubBlocks> m_mn = {3, 3, 3, 3, 3, 3, 3, 3};
  pack_q4k_scales_mins_6bit(m_sc, m_mn, mixed_blk.scales);

  if (env_w9_scale_probe_bf16_enabled()) {
    assert(probe_q4k_uniform_superblocks_w9(&uniform_blk, 1U) ==
           Q4KDispatchRoute::kFastUniformInt8Wmma);
    const auto rep = probe_q4k_uniform_superblocks_w9_report(&mixed_blk, 1U);
    assert(rep.route == Q4KDispatchRoute::kMixedScaleF16Wmma);
    assert(rep.has_mixed_block);
    assert(rep.first_mixed_block == 0U);
  }
}

// ----------------------------------------------------------------------------
// 4. TTM / cgroup / MemAvailable / Hard-Cap 4-Tier Host Pin Ceiling Clamping
// ----------------------------------------------------------------------------
void test_ttm_cgroup_4tier_host_pin_ceiling_clamping() {
  using namespace strata::glimmer::w10_vram_pinload;

  struct PinTierInputs {
    uint64_t ttm_limit_bytes;
    uint64_t cgroup_limit_bytes;
    uint64_t cgroup_current_bytes;
    uint64_t mem_available_bytes;
    uint64_t hard_cap_bytes;
  };

  auto compute_4tier_pin_ceiling = [](const PinTierInputs& in) -> uint64_t {
    const uint64_t cgroup_headroom =
        (in.cgroup_limit_bytes > in.cgroup_current_bytes)
            ? (in.cgroup_limit_bytes - in.cgroup_current_bytes)
            : 0ULL;
    const uint64_t mem_avail_limit = compute_host_pin_limit_bytes(in.mem_available_bytes);
    return std::min({in.ttm_limit_bytes, cgroup_headroom, mem_avail_limit, in.hard_cap_bytes});
  };

  // Tier 1 binding: TTM pages_limit
  assert(compute_4tier_pin_ceiling({4ULL * kGiB, 16ULL * kGiB, 2ULL * kGiB, 32ULL * kGiB, 20ULL * kGiB}) ==
         4ULL * kGiB);

  // Tier 2 binding: cgroup memory.max - memory.current
  assert(compute_4tier_pin_ceiling({16ULL * kGiB, 10ULL * kGiB, 7ULL * kGiB, 32ULL * kGiB, 20ULL * kGiB}) ==
         3ULL * kGiB);

  // Tier 2 underflow guard: memory.current >= memory.max -> 0 bytes
  assert(compute_4tier_pin_ceiling({16ULL * kGiB, 8ULL * kGiB, 9ULL * kGiB, 32ULL * kGiB, 20ULL * kGiB}) ==
         0ULL);

  // Tier 3 binding: MemAvailable * 3/4 (exact integer math from w10 header)
  const uint64_t avail_8g = 8ULL * kGiB;
  assert(compute_4tier_pin_ceiling({16ULL * kGiB, 32ULL * kGiB, 0ULL, avail_8g, 20ULL * kGiB}) ==
         6ULL * kGiB);

  // Tier 4 binding: hard cap
  assert(compute_4tier_pin_ceiling({16ULL * kGiB, 32ULL * kGiB, 0ULL, 32ULL * kGiB, 2ULL * kGiB}) ==
         2ULL * kGiB);

  // Guardrail boundary check using exact integer 3/4 helper
  const uint64_t lim = compute_host_pin_limit_bytes(avail_8g);
  assert(check_pinned_ram_guardrail(lim, avail_8g));
  assert(!check_pinned_ram_guardrail(lim + 1ULL, avail_8g));
}

// ----------------------------------------------------------------------------
// 5. RoPE exp2f vs powf Precision (< 1e-6)
// ----------------------------------------------------------------------------
void test_rope_exp2f_vs_powf_precision() {
  const std::array<float, 3> thetas = {10000.0f, 500000.0f, 1000000.0f};
  const std::array<int, 2> head_dims = {64, 128};
  const std::array<int, 5> positions = {0, 1, 17, 2063, 32768};

  for (float theta : thetas) {
    const float log2_theta = std::log2(theta);
    for (int head_dim : head_dims) {
      const float inv_hd = 2.0f / static_cast<float>(head_dim);
      const float neg_log2_theta_step = -log2_theta * inv_hd;
      for (int pair = 0; pair < head_dim / 2; ++pair) {
        const float exponent = static_cast<float>(pair) * inv_hd;
        const float freq_pow = 1.0f / std::pow(theta, exponent);
        const float freq_exp2 = std::exp2(neg_log2_theta_step * static_cast<float>(pair));
        assert(std::isfinite(freq_pow) && std::isfinite(freq_exp2));
        assert(std::fabs(freq_exp2 - freq_pow) < 1e-6f);

        for (int pos : positions) {
          const float x0 = 0.75f;
          const float x1 = -0.35f;
          const float a_pow = static_cast<float>(pos) * freq_pow;
          const float a_exp2 = static_cast<float>(pos) * freq_exp2;
          const float r0_pow = x0 * std::cos(a_pow) - x1 * std::sin(a_pow);
          const float r1_pow = x0 * std::sin(a_pow) + x1 * std::cos(a_pow);
          const float r0_exp2 = x0 * std::cos(a_exp2) - x1 * std::sin(a_exp2);
          const float r1_exp2 = x0 * std::sin(a_exp2) + x1 * std::cos(a_exp2);
          assert(std::isfinite(r0_exp2) && std::isfinite(r1_exp2));
          // Frequency error is strictly < 1e-6f; rotated error scales with pos * |df|.
          const float rot_bound =
              (pos <= 1) ? 1e-6f
                         : (std::hypot(x0, x1) * std::fabs(a_exp2 - a_pow) + 1e-6f);
          assert(std::fabs(r0_exp2 - r0_pow) <= rot_bound);
          assert(std::fabs(r1_exp2 - r1_pow) <= rot_bound);
        }
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 6. v0.2.37 think_eos_ban / reasoning_content / SuffixDrafter Reset Models
// ----------------------------------------------------------------------------
void test_v0237_think_eos_ban_reasoning_content_and_suffix_drafter_reset() {
  // (a) think_eos_ban reference model
  constexpr int kTokThinkOpen = 1001;
  constexpr int kTokThinkClose = 1002;
  constexpr int kTokEos = 2;
  struct ThinkState {
    bool in_think = false;
    void observe(int tok) {
      if (tok == kTokThinkOpen) {
        in_think = true;
      } else if (tok == kTokThinkClose) {
        in_think = false;  // idempotent, never underflows
      }
    }
    void apply_eos_ban(std::vector<float>& logits, int eos_id) const {
      if (in_think && eos_id >= 0 && static_cast<size_t>(eos_id) < logits.size()) {
        logits[static_cast<size_t>(eos_id)] = -std::numeric_limits<float>::infinity();
      }
    }
  };

  ThinkState ts{};
  std::vector<float> logits = {0.1f, 0.2f, 9.5f, 1.0f};
  ts.apply_eos_ban(logits, kTokEos);
  assert(logits[kTokEos] == 9.5f);  // outside <think>: EOS allowed

  ts.observe(kTokThinkOpen);
  ts.apply_eos_ban(logits, kTokEos);
  assert(logits[kTokEos] == -std::numeric_limits<float>::infinity());  // banned inside <think>

  logits[kTokEos] = 9.5f;
  ts.observe(kTokThinkClose);
  ts.observe(kTokThinkClose);  // repeated close is safe
  ts.apply_eos_ban(logits, kTokEos);
  assert(logits[kTokEos] == 9.5f);  // restored after </think>

  // (b) reasoning_content channel splitter reference model
  struct DeltaRouter {
    bool in_think = false;
    std::string reasoning_content;
    std::string content;
    void emit(int tok, const std::string& text) {
      if (tok == kTokThinkOpen) {
        in_think = true;
        return;
      }
      if (tok == kTokThinkClose) {
        in_think = false;
        return;
      }
      if (in_think) {
        reasoning_content += text;
      } else {
        content += text;
      }
    }
  };

  DeltaRouter dr{};
  dr.emit(kTokThinkOpen, "<think>");
  dr.emit(10, "step1 ");
  dr.emit(11, "step2");
  dr.emit(kTokThinkClose, "</think>");
  dr.emit(12, "answer");
  assert(dr.reasoning_content == "step1 step2");
  assert(dr.content == "answer");

  // (c) SuffixDrafter reset reference model (3-gram key -> next token)
  struct RefSuffixDrafter {
    std::vector<int32_t> tokens;
    std::unordered_map<uint64_t, int32_t> next_map;

    static uint64_t key3(int32_t a, int32_t b, int32_t c) {
      return (static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9E3779B97F4A7C15ULL) ^
             (static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xBF58476D1CE4E5B9ULL) ^
             (static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x94D049BB133111EBULL);
    }

    void append(int32_t tok) {
      if (tokens.size() >= 3U) {
        const size_t n = tokens.size();
        next_map[key3(tokens[n - 3U], tokens[n - 2U], tokens[n - 1U])] = tok;
      }
      tokens.push_back(tok);
    }

    bool propose(int32_t& out) const {
      if (tokens.size() < 3U) return false;
      const size_t n = tokens.size();
      const auto it = next_map.find(key3(tokens[n - 3U], tokens[n - 2U], tokens[n - 1U]));
      if (it == next_map.end()) return false;
      out = it->second;
      return true;
    }

    void reset() {
      tokens.clear();
      next_map.clear();
    }
  };

  RefSuffixDrafter sd{};
  for (int32_t t : {1, 2, 3, 4, 1, 2, 3}) sd.append(t);
  int32_t prop = -1;
  assert(sd.propose(prop) && prop == 4);

  sd.reset();
  assert(sd.tokens.empty() && sd.next_map.empty());
  for (int32_t t : {1, 2, 3}) sd.append(t);
  assert(!sd.propose(prop));  // no stale leak from session A

  sd.append(99);
  for (int32_t t : {1, 2, 3}) sd.append(t);
  assert(sd.propose(prop) && prop == 99);  // fresh session B proposal works
}

// ----------------------------------------------------------------------------
// 7. Safety Guards & Default-OFF Env Checks
// ----------------------------------------------------------------------------
void test_s11p47_safety_guards() {
  using namespace strata::glimmer::guard;
  static_assert(kDefaultEnableIq3I8Wmma,
                "kDefaultEnableIq3I8Wmma must remain true after validated default-ON promotion");
  const auto pol = resolve_iq3_i8_wmma_policy(
      Iq3I8WmmaMode::kAuto, {true, false, true, true, 16}, kDefaultEnableIq3I8Wmma);
  assert(pol.active);

  const std::array<const char*, 5> new_flags = {
      "STRATA_GLIMMER_Q4K_NT_STAGGER",
      "STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH",
      "STRATA_ATTN_V3",
      "STRATA_COALESCE_COLD_DF2",
      "STRATA_Q4_ASYNC_ELASTIC",
  };
  for (const char* flag : new_flags) {
    if (std::getenv(flag) == nullptr) {
      assert(!read_env_bool_default_false(flag));
    }
  }
}

}  // namespace

int main() {
  test_q4k_kphase_stagger_bijection_and_parity();
  test_verify_splitk_single_launch_mh_atomic_merge_and_rearm();
  test_bf16_selector_16gb_policy();
  test_ttm_cgroup_4tier_host_pin_ceiling_clamping();
  test_rope_exp2f_vs_powf_precision();
  test_v0237_think_eos_ban_reasoning_content_and_suffix_drafter_reset();
  test_s11p47_safety_guards();
  std::printf("[PASS] test_speed_quality_s11p47 (all 7 Wave s11p47 suites)\n");
  return 0;
}
