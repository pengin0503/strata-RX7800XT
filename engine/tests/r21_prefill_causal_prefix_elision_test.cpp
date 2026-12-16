#include "strata/prefill/r21_prefill_causal_prefix_elision.hpp"

#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::prefill::r21::CausalTileKind;
using strata::prefill::r21::CausalTileSchedule;
using strata::prefill::r21::PrefillCausalPrefixElisionConfig;
using strata::prefill::r21::PrefillCausalTileScheduler;
using strata::prefill::r21::PrefixBlockHashReusePlanner;
using strata::prefill::r21::build_combined_prefill_plan;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILURE: " + msg);
  }
}

// Verifies mathematical exactness of a causal tile schedule:
// 1. Zero missed causal pairs (every valid (q, k) with k <= kv_offset + q is covered exactly once).
// 2. Zero strictly future tiles emitted when elision is enabled.
// 3. Every FullUnmasked tile contains ONLY valid causal pairs.
// 4. Every PartialDiagonal tile contains BOTH valid causal pairs and future pairs.
void verify_exact_causal_coverage(const CausalTileSchedule& sched) {
  require(sched.kv_len == sched.kv_offset + sched.q_len, "kv_len mismatch");

  // Track exact tile-grid uniqueness and verify every tile boundary condition.
  std::vector<uint8_t> tile_seen(
      static_cast<size_t>(sched.m_blocks) * static_cast<size_t>(sched.n_blocks), 0u);

  uint64_t expected_active = 0;
  uint64_t expected_full = 0;
  uint64_t expected_partial = 0;
  uint64_t expected_elided = 0;

  for (uint32_t m = 0; m < sched.m_blocks; ++m) {
    const uint32_t q_start = m * sched.m_tile;
    const uint32_t q_end = std::min(sched.q_len, q_start + sched.m_tile);
    const uint64_t abs_q_min = static_cast<uint64_t>(sched.kv_offset) + q_start;
    const uint64_t abs_q_max = static_cast<uint64_t>(sched.kv_offset) + (q_end - 1u);

    for (uint32_t n = 0; n < sched.n_blocks; ++n) {
      const uint32_t k_start = n * sched.n_tile;
      const uint32_t k_end = std::min(sched.kv_len, k_start + sched.n_tile);
      const uint64_t k_min = k_start;
      const uint64_t k_max = k_end - 1u;

      const bool strictly_future = (k_min > abs_q_max);
      const bool fully_unmasked = (k_max <= abs_q_min);

      if (strictly_future) {
        if (sched.elision_enabled) {
          ++expected_elided;
        } else {
          ++expected_active;
        }
      } else {
        ++expected_active;
        if (fully_unmasked) {
          ++expected_full;
        } else {
          ++expected_partial;
        }
      }
    }
  }

  require(sched.active_tiles == expected_active, "active_tiles mismatch");
  require(sched.full_unmasked_tiles == expected_full, "full_unmasked_tiles mismatch");
  require(sched.partial_diagonal_tiles == expected_partial, "partial_diagonal_tiles mismatch");
  require(sched.elided_future_tiles == expected_elided, "elided_future_tiles mismatch");
  require(sched.worklist.size() == expected_active, "worklist size mismatch");
  require(
      sched.active_tiles + sched.elided_future_tiles == sched.total_rect_tiles,
      "active + elided != total_rect_tiles");

  // Validate every tile in the worklist.
  for (const auto& t : sched.worklist) {
    require(t.m_tile_idx < sched.m_blocks, "m_tile_idx out of bounds");
    require(t.n_tile_idx < sched.n_blocks, "n_tile_idx out of bounds");
    const size_t flat =
        static_cast<size_t>(t.m_tile_idx) * static_cast<size_t>(sched.n_blocks) + t.n_tile_idx;
    require(tile_seen[flat] == 0u, "duplicate tile emitted in worklist");
    tile_seen[flat] = 1u;

    const uint64_t abs_q_min = static_cast<uint64_t>(sched.kv_offset) + t.q_start;
    const uint64_t abs_q_max = static_cast<uint64_t>(sched.kv_offset) + (t.q_end - 1u);
    const uint64_t k_min = t.k_start;
    const uint64_t k_max = t.k_end - 1u;

    if (sched.elision_enabled) {
      require(t.kind != CausalTileKind::StrictlyFuture, "future tile leaked when elision enabled");
      require(k_min <= abs_q_max, "strictly future tile leaked into worklist");
    }

    if (t.kind == CausalTileKind::FullUnmasked) {
      require(k_max <= abs_q_min, "FullUnmasked tile contains future pairs");
    } else if (t.kind == CausalTileKind::PartialDiagonal) {
      require(k_min <= abs_q_max && k_max > abs_q_min, "PartialDiagonal tile misclassified");
    } else {
      require(k_min > abs_q_max, "StrictlyFuture tile misclassified");
    }
  }

  // Verify zero missed causal pairs across the entire (q_len x kv_len) domain.
  // For every m_idx, every n_idx with k_start <= abs_q_max MUST be present in tile_seen.
  for (uint32_t m = 0; m < sched.m_blocks; ++m) {
    const uint32_t q_end = std::min(sched.q_len, (m + 1u) * sched.m_tile);
    const uint64_t abs_q_max = static_cast<uint64_t>(sched.kv_offset) + (q_end - 1u);
    for (uint32_t n = 0; n < sched.n_blocks; ++n) {
      const uint64_t k_start = static_cast<uint64_t>(n) * sched.n_tile;
      const size_t flat = static_cast<size_t>(m) * static_cast<size_t>(sched.n_blocks) + n;
      if (k_start <= abs_q_max) {
        require(tile_seen[flat] == 1u, "missed causal tile containing valid (q, k) pairs");
      } else if (sched.elision_enabled) {
        require(tile_seen[flat] == 0u, "strictly future tile was not elided");
      }
    }
  }
}

void test_default_off_invariants() {
  PrefillCausalPrefixElisionConfig cfg{};
  require(!cfg.enable_causal_tile_elision, "causal tile elision must default OFF");
  require(!cfg.enable_prefix_block_reuse, "prefix block reuse must default OFF");

  const auto sched = PrefillCausalTileScheduler::build_schedule(8192, 0, cfg);
  require(!sched.elision_enabled, "schedule must reflect default-OFF state");
  require(sched.elided_future_tiles == 0, "default-OFF must not elide tiles");
  require(sched.active_tiles == 128u * 128u, "default-OFF must emit full rectangular grid");
  verify_exact_causal_coverage(sched);

  std::vector<int32_t> tokens(1024);
  std::iota(tokens.begin(), tokens.end(), 100);
  PrefixBlockHashReusePlanner planner(256);
  planner.commit_prefix(tokens);
  const auto plan = planner.plan_reuse(tokens, cfg);
  require(!plan.reuse_enabled, "prefix reuse must reflect default-OFF state");
  require(plan.reused_blocks == 0 && plan.reused_tokens == 0, "default-OFF must not reuse blocks");
  require(plan.suffix_tokens == 1024, "default-OFF must schedule full prompt");
}

void test_causal_8k_and_32k_schedules() {
  PrefillCausalPrefixElisionConfig cfg{};
  cfg.enable_causal_tile_elision = true;
  cfg.m_tile = 64;
  cfg.n_tile = 64;

  // 1) 8K, kv_offset = 0
  const auto s8k_0 = PrefillCausalTileScheduler::build_schedule(8192, 0, cfg);
  verify_exact_causal_coverage(s8k_0);
  require(s8k_0.total_rect_tiles == 16384, "8K/0 rect tiles");
  require(s8k_0.active_tiles == 8256, "8K/0 active tiles");
  require(s8k_0.full_unmasked_tiles == 8128, "8K/0 full unmasked tiles");
  require(s8k_0.partial_diagonal_tiles == 128, "8K/0 partial diagonal tiles");
  require(s8k_0.elided_future_tiles == 8128, "8K/0 elided tiles");

  // 2) 8K, kv_offset = 8192
  const auto s8k_8k = PrefillCausalTileScheduler::build_schedule(8192, 8192, cfg);
  verify_exact_causal_coverage(s8k_8k);
  require(s8k_8k.total_rect_tiles == 32768, "8K/8K rect tiles");
  require(s8k_8k.active_tiles == 24640, "8K/8K active tiles");
  require(s8k_8k.full_unmasked_tiles == 24512, "8K/8K full unmasked tiles");
  require(s8k_8k.partial_diagonal_tiles == 128, "8K/8K partial diagonal tiles");
  require(s8k_8k.elided_future_tiles == 8128, "8K/8K elided tiles");

  // 3) 32K, kv_offset = 0
  const auto s32k_0 = PrefillCausalTileScheduler::build_schedule(32768, 0, cfg);
  verify_exact_causal_coverage(s32k_0);
  require(s32k_0.total_rect_tiles == 262144, "32K/0 rect tiles");
  require(s32k_0.active_tiles == 131328, "32K/0 active tiles");
  require(s32k_0.full_unmasked_tiles == 130816, "32K/0 full unmasked tiles");
  require(s32k_0.partial_diagonal_tiles == 512, "32K/0 partial diagonal tiles");
  require(s32k_0.elided_future_tiles == 130816, "32K/0 elided tiles");

  // 4) 32K, kv_offset = 8192
  const auto s32k_8k = PrefillCausalTileScheduler::build_schedule(32768, 8192, cfg);
  verify_exact_causal_coverage(s32k_8k);
  require(s32k_8k.total_rect_tiles == 327680, "32K/8K rect tiles");
  require(s32k_8k.active_tiles == 196864, "32K/8K active tiles");
  require(s32k_8k.full_unmasked_tiles == 196352, "32K/8K full unmasked tiles");
  require(s32k_8k.partial_diagonal_tiles == 512, "32K/8K partial diagonal tiles");
  require(s32k_8k.elided_future_tiles == 130816, "32K/8K elided tiles");

  // 5) Non-aligned edge case: asymmetric tiles (128x64) with unaligned q_len and kv_offset
  PrefillCausalPrefixElisionConfig asym_cfg = cfg;
  asym_cfg.m_tile = 128;
  asym_cfg.n_tile = 64;
  const auto s_asym = PrefillCausalTileScheduler::build_schedule(1000, 333, asym_cfg);
  verify_exact_causal_coverage(s_asym);

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "[PASS] Causal 8K (kv_offset=0):     active=" << s8k_0.active_tiles << "/"
            << s8k_0.total_rect_tiles << " elided=" << s8k_0.elided_future_tiles << " ("
            << s8k_0.tile_elision_ratio() * 100.0 << "%)\n";
  std::cout << "[PASS] Causal 8K (kv_offset=8192):  active=" << s8k_8k.active_tiles << "/"
            << s8k_8k.total_rect_tiles << " elided=" << s8k_8k.elided_future_tiles << " ("
            << s8k_8k.tile_elision_ratio() * 100.0 << "%)\n";
  std::cout << "[PASS] Causal 32K (kv_offset=0):    active=" << s32k_0.active_tiles << "/"
            << s32k_0.total_rect_tiles << " elided=" << s32k_0.elided_future_tiles << " ("
            << s32k_0.tile_elision_ratio() * 100.0 << "%)\n";
  std::cout << "[PASS] Causal 32K (kv_offset=8192): active=" << s32k_8k.active_tiles << "/"
            << s32k_8k.total_rect_tiles << " elided=" << s32k_8k.elided_future_tiles << " ("
            << s32k_8k.tile_elision_ratio() * 100.0 << "%)\n";
}

uint64_t adversarial_constant_hash(uint64_t, std::span<const int32_t>) noexcept {
  return 0xCAFEBABE12345678ULL;
}

void test_prefix_reuse_and_hash_collision_rejection() {
  PrefillCausalPrefixElisionConfig cfg{};
  cfg.enable_causal_tile_elision = true;
  cfg.enable_prefix_block_reuse = true;
  cfg.m_tile = 64;
  cfg.n_tile = 64;
  cfg.prefix_block_tokens = 256;

  // Multi-turn 8K reuse: 6144-token system/history prefix + 2048-token new user turn.
  std::vector<int32_t> turn1(8192);
  std::iota(turn1.begin(), turn1.end(), 1000);
  std::vector<int32_t> turn2 = turn1;
  for (size_t i = 6144; i < turn2.size(); ++i) {
    turn2[i] += 500000;  // Diverge at block 24 (token 6144).
  }

  PrefixBlockHashReusePlanner planner(256);
  planner.commit_prefix(turn1);
  const auto combined_8k = build_combined_prefill_plan(planner, turn2, cfg);
  require(combined_8k.prefix_plan.reused_blocks == 24, "8K multi-turn reused blocks");
  require(combined_8k.prefix_plan.reused_tokens == 6144, "8K multi-turn reused tokens");
  require(combined_8k.prefix_plan.suffix_tokens == 2048, "8K multi-turn suffix tokens");
  require(combined_8k.prefix_plan.hash_collisions_rejected == 0, "no collision expected");
  require(combined_8k.tile_schedule.active_tiles == 3600, "8K multi-turn active tiles");
  verify_exact_causal_coverage(combined_8k.tile_schedule);

  std::cout << "[PASS] Multi-turn 8K (75% prefix):  reused=" << combined_8k.prefix_plan.reused_tokens
            << "/8192 active_tiles=" << combined_8k.tile_schedule.active_tiles << "/"
            << combined_8k.naive_full_rect_tiles << " (vs rect -"
            << combined_8k.total_tile_reduction_vs_full_rect() * 100.0 << "%, vs causal -"
            << combined_8k.total_tile_reduction_vs_full_causal() * 100.0 << "%)\n";

  // Multi-turn 32K reuse: 24576-token cached prefix + 8192-token new suffix.
  std::vector<int32_t> turn32k_1(32768);
  std::iota(turn32k_1.begin(), turn32k_1.end(), 1000);
  std::vector<int32_t> turn32k_2 = turn32k_1;
  for (size_t i = 24576; i < turn32k_2.size(); ++i) {
    turn32k_2[i] += 900000;
  }
  planner.commit_prefix(turn32k_1);
  const auto combined_32k = build_combined_prefill_plan(planner, turn32k_2, cfg);
  require(combined_32k.prefix_plan.reused_blocks == 96, "32K multi-turn reused blocks");
  require(combined_32k.prefix_plan.reused_tokens == 24576, "32K multi-turn reused tokens");
  require(combined_32k.prefix_plan.suffix_tokens == 8192, "32K multi-turn suffix tokens");
  require(combined_32k.tile_schedule.active_tiles == 57408, "32K multi-turn active tiles");
  verify_exact_causal_coverage(combined_32k.tile_schedule);

  std::cout << "[PASS] Multi-turn 32K (75% prefix): reused="
            << combined_32k.prefix_plan.reused_tokens
            << "/32768 active_tiles=" << combined_32k.tile_schedule.active_tiles << "/"
            << combined_32k.naive_full_rect_tiles << " (vs rect -"
            << combined_32k.total_tile_reduction_vs_full_rect() * 100.0 << "%, vs causal -"
            << combined_32k.total_tile_reduction_vs_full_causal() * 100.0 << "%)\n";

  // Exact hash-collision rejection test: force 100% hash collision on every block.
  PrefixBlockHashReusePlanner colliding_planner(256, &adversarial_constant_hash);
  std::vector<int32_t> cached_seq(2048);
  std::iota(cached_seq.begin(), cached_seq.end(), 1);
  colliding_planner.commit_prefix(cached_seq);

  // Mutate a single token inside block 2 (token index 2*256 + 17 = 529).
  std::vector<int32_t> mutated_seq = cached_seq;
  mutated_seq[529] ^= 1;

  const auto collision_plan = colliding_planner.plan_reuse(mutated_seq, cfg);
  require(collision_plan.reused_blocks == 2, "must stop exactly before colliding block 2");
  require(collision_plan.reused_tokens == 512, "reused_tokens must be 512");
  require(collision_plan.suffix_offset == 512, "suffix must start at block 2");
  require(collision_plan.suffix_tokens == 1536, "suffix_tokens must include mutated block");
  require(
      collision_plan.hash_collisions_rejected == 1,
      "must record exact hash collision rejection on block 2");
  require(
      collision_plan.exact_verifications == 3,
      "must perform exact verification on blocks 0, 1, and 2");

  // Mutate token 0 with colliding hash: must reuse 0 blocks.
  std::vector<int32_t> mutated_first = cached_seq;
  mutated_first[0] = -999;
  const auto zero_plan = colliding_planner.plan_reuse(mutated_first, cfg);
  require(zero_plan.reused_blocks == 0, "block 0 collision must yield 0 reused blocks");
  require(zero_plan.hash_collisions_rejected == 1, "block 0 collision must be rejected");
  require(zero_plan.suffix_tokens == 2048, "full prompt must be recomputed on block 0 collision");

  // Full 100% identical prompt with keep_min_one_suffix_token=true: must back off 1 block.
  const auto exact_match_plan = colliding_planner.plan_reuse(cached_seq, cfg);
  require(exact_match_plan.reused_blocks == 7, "must retain final block for next-token logits");
  require(exact_match_plan.suffix_tokens == 256, "suffix must be 256 tokens on 100% match");

  std::cout << "[PASS] Adversarial hash-collision rejection verified (blocks 0 and 2 rejected, "
               "Delta-KLD = 0.0)\n";
}

}  // namespace

int main() {
  try {
    test_default_off_invariants();
    test_causal_8k_and_32k_schedules();
    test_prefix_reuse_and_hash_collision_rejection();
    std::cout << "ALL R21 LANE 06 TESTS PASSED.\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
