// ============================================================================
// Strata RX 7800 XT (gfx1101 / RDNA3) - R24 GPU-MCU Phase 2
// Lane 05: Autonomous Multi-Step Decode Burst Loop Verification & Benchmark
// ============================================================================

#include "engine/gpu_mcu/r24_autonomous_decode_burst.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::r24::gpu_mcu;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                     \
  do {                                                                        \
    if (!(cond)) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_TRUE(%s)\n",                 \
                   __FILE__, __LINE__, #cond);                                \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

#define EXPECT_EQ(a, b)                                                       \
  do {                                                                        \
    const auto _va = (a);                                                     \
    const auto _vb = (b);                                                     \
    if (!(_va == _vb)) {                                                      \
      std::fprintf(stderr, "[FAIL] %s:%d: EXPECT_EQ(%s, %s)\n",               \
                   __FILE__, __LINE__, #a, #b);                               \
      ++g_failures;                                                           \
    }                                                                         \
  } while (0)

// Deterministic pseudo-random logit generator keyed solely by
// (request_seed, seq_pos, current_token) so host-driven step-by-step decode
// and autonomous multi-step burst decode observe identical logits at every
// sequence position.
void fill_deterministic_logits(uint64_t req_seed,
                               uint32_t seq_pos,
                               int32_t current_token,
                               int32_t eos_token_id,
                               int32_t stop_token_id,
                               uint32_t forced_eos_step,
                               uint32_t forced_stop_step,
                               uint32_t generated_so_far,
                               uint32_t vocab_size,
                               float* out_logits) noexcept {
  uint64_t h = req_seed ^ (static_cast<uint64_t>(seq_pos) * 0x9E3779B97F4A7C15ull) ^
               (static_cast<uint64_t>(static_cast<uint32_t>(current_token)) * 0xBF58476D1CE4E5B9ull);
  auto next_u32 = [&h]() noexcept -> uint32_t {
    h ^= h >> 30u;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 27u;
    h *= 0x94D049BB133111EBull;
    h ^= h >> 31u;
    return static_cast<uint32_t>(h & 0xFFFFFFFFull);
  };

  for (uint32_t v = 0u; v < vocab_size; ++v) {
    const uint32_t r = next_u32();
    out_logits[v] = static_cast<float>(static_cast<int32_t>(r & 0x3FFu) - 512) * 0.01f;
  }

  if (eos_token_id >= 0 && static_cast<uint32_t>(eos_token_id) < vocab_size) {
    out_logits[eos_token_id] = -20.0f;
  }
  if (stop_token_id >= 0 && static_cast<uint32_t>(stop_token_id) < vocab_size) {
    out_logits[stop_token_id] = -20.0f;
  }

  if (forced_eos_step > 0u && (generated_so_far + 1u) == forced_eos_step &&
      eos_token_id >= 0 && static_cast<uint32_t>(eos_token_id) < vocab_size) {
    out_logits[eos_token_id] = 42.0f;
  } else if (forced_stop_step > 0u && (generated_so_far + 1u) == forced_stop_step &&
             stop_token_id >= 0 && static_cast<uint32_t>(stop_token_id) < vocab_size) {
    out_logits[stop_token_id] = 41.0f;
  }
}

struct RequestSpec {
  uint8_t  slot_id{0u};
  uint32_t generation{1u};
  uint64_t seed{0u};
  uint32_t prompt_len{16u};
  uint32_t max_gen_len{32u};
  int32_t  initial_token{1};
  int32_t  eos_token_id{2};
  int32_t  stop_token_id{3};
  uint32_t forced_eos_step{0u};  // 0 = disabled
  uint32_t forced_stop_step{0u}; // 0 = disabled
};

struct EpisodeMetrics {
  uint64_t requests_completed{0u};
  uint64_t tokens_generated{0u};
  uint64_t burst_host_epochs{0u};
  uint64_t baseline_host_epochs{0u};
  uint64_t fault_rollbacks{0u};
  uint64_t kv_cap_clamps{0u};
  uint64_t pages_trimmed{0u};
  uint64_t token_mismatches{0u};
  double   max_delta_kld{0.0};
};

// ----------------------------------------------------------------------------
// Unit Test 1: Hard Invariants & Dynamic Environment Parsing
// ----------------------------------------------------------------------------
void test_invariants_and_env() {
  EXPECT_EQ(alignof(RequestSlotState), 16u);
  EXPECT_EQ(alignof(SlotCheckpoint), 16u);
  EXPECT_EQ(alignof(CompactBatchMap), 16u);
  EXPECT_EQ(alignof(OutputRingEntry), 16u);
  EXPECT_EQ(alignof(BurstOutputRing), 16u);
  EXPECT_EQ(alignof(BurstControlBlock), 16u);
  EXPECT_EQ(alignof(KvPagePool), 16u);

  EXPECT_EQ(default_burst_steps(RuntimeMode::Batch), 16u);
  EXPECT_EQ(default_burst_steps(RuntimeMode::Serve), 8u);
  EXPECT_EQ(default_safe_cap_mib(DisplayMode::Headless), 15872u);
  EXPECT_EQ(default_safe_cap_mib(DisplayMode::Display), 15360u);

  // Verify dynamic env reads (no static caching)
  ::unsetenv("STRATA_HIP_SAFE_CAP_MIB");
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Headless), 15872u);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Display), 15360u);

  ::setenv("STRATA_HIP_SAFE_CAP_MIB", "14000", 1);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Headless), 14000u);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Display), 14000u);

  // Exceeding physical safe cap clamps to mode cap (strict 0-SSD spill)
  ::setenv("STRATA_HIP_SAFE_CAP_MIB", "99999", 1);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Headless), 15872u);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Display), 15360u);

  // Malformed values safely fall back
  ::setenv("STRATA_HIP_SAFE_CAP_MIB", "not_a_number", 1);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Headless), 15872u);
  ::setenv("STRATA_HIP_SAFE_CAP_MIB", "12345abc", 1);
  EXPECT_EQ(query_hip_safe_cap_mib(DisplayMode::Display), 15360u);
  ::unsetenv("STRATA_HIP_SAFE_CAP_MIB");

  // Dynamic burst steps env
  ::unsetenv("STRATA_R24_BURST_STEPS");
  EXPECT_EQ(query_burst_steps(RuntimeMode::Batch), 16u);
  EXPECT_EQ(query_burst_steps(RuntimeMode::Serve), 8u);
  ::setenv("STRATA_R24_BURST_STEPS", "24", 1);
  EXPECT_EQ(query_burst_steps(RuntimeMode::Serve), 24u);
  ::setenv("STRATA_R24_BURST_STEPS", "64", 1);
  EXPECT_EQ(query_burst_steps(RuntimeMode::Batch), 32u);
  ::setenv("STRATA_R24_BURST_STEPS", "0", 1);
  EXPECT_EQ(query_burst_steps(RuntimeMode::Batch), 1u);
  ::unsetenv("STRATA_R24_BURST_STEPS");
}

// ----------------------------------------------------------------------------
// Unit Test 2: Physical Slot Compaction, Generation Tracking & Disjoint Check
// ----------------------------------------------------------------------------
void test_compaction_and_disjoint_ownership() {
  RequestSlotState slots[kMaxConcurrentRequests]{};
  for (uint32_t s = 0u; s < kMaxConcurrentRequests; ++s) {
    slots[s].reset_slot();
  }

  // Populate sparse slots: 1, 5, 11, 15
  const uint8_t chosen_slots[4] = {1u, 5u, 11u, 15u};
  uint16_t mask = 0u;
  uint32_t next_pid = 10u;
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint8_t s = chosen_slots[i];
    mask = static_cast<uint16_t>(mask | (1u << s));
    slots[s].active = 1u;
    slots[s].generation = 7u + i;
    slots[s].request_handle_key = make_request_handle_key(slots[s].generation, s);
    slots[s].seq_len = 20u;
    slots[s].max_gen_len = 32u;
    slots[s].page_count = 2u;
    slots[s].reserved_page_count = 2u;
    slots[s].page_ids[0] = next_pid++;
    slots[s].page_ids[1] = next_pid++;
  }

  const CompactBatchMap map = compact_active_slots(slots, mask);
  EXPECT_EQ(map.active_count, 4u);
  EXPECT_EQ(map.active_mask, mask);
  EXPECT_EQ(map.row_slots[0], 1u);
  EXPECT_EQ(map.row_slots[1], 5u);
  EXPECT_EQ(map.row_slots[2], 11u);
  EXPECT_EQ(map.row_slots[3], 15u);
  EXPECT_EQ(map.slot_to_row[5], 1u);
  EXPECT_EQ(map.slot_to_row[0], kInvalidSlot);

  EXPECT_TRUE(batch_pages_disjoint(slots, map));

  // Inject cross-request page collision between slot 5 and slot 15
  const uint32_t saved_pid = slots[15].page_ids[1];
  slots[15].page_ids[1] = slots[5].page_ids[0];
  uint32_t conflict_page = kInvalidPageId;
  uint8_t slot_a = kInvalidSlot;
  uint8_t slot_b = kInvalidSlot;
  EXPECT_TRUE(!batch_pages_disjoint(slots, map, &conflict_page, &slot_a, &slot_b));
  EXPECT_EQ(conflict_page, slots[5].page_ids[0]);
  EXPECT_EQ(slot_a, 5u);
  EXPECT_EQ(slot_b, 15u);

  // Restore and test intra-slot duplicate detection
  slots[15].page_ids[1] = saved_pid;
  EXPECT_TRUE(batch_pages_disjoint(slots, map));
  slots[1].page_ids[1] = slots[1].page_ids[0];
  EXPECT_TRUE(!batch_pages_disjoint(slots, map, &conflict_page, &slot_a, &slot_b));
  EXPECT_EQ(slot_a, 1u);
  EXPECT_EQ(slot_b, 1u);
  slots[1].page_ids[1] = 11u;

  // Test stale generation rejection during compact_active_slots
  slots[11].generation += 1u;
  const CompactBatchMap map2 = compact_active_slots(slots, mask);
  EXPECT_EQ(map2.active_count, 3u);
  EXPECT_EQ(map2.slot_to_row[11], kInvalidSlot);
}

// ----------------------------------------------------------------------------
// Unit Test 3: Banker-Safe KV Cap Clamping & Fault Rollback (0 Leaked Pages)
// ----------------------------------------------------------------------------
void test_banker_clamping_and_fault_rollback() {
  KvPagePool pool_headless{};
  EXPECT_TRUE(pool_headless.initialize(DisplayMode::Headless, 10240u, 1024u * 1024u, 16u));
  EXPECT_EQ(pool_headless.safe_cap_mib, 15872u);
  EXPECT_EQ(pool_headless.total_pages, 5632u);
  EXPECT_EQ(pool_headless.ssd_spill_bytes, 0u);
  EXPECT_TRUE(pool_headless.invariants_ok());

  KvPagePool pool_display{};
  EXPECT_TRUE(pool_display.initialize(DisplayMode::Display, 10240u, 1024u * 1024u, 16u));
  EXPECT_EQ(pool_display.safe_cap_mib, 15360u);
  EXPECT_EQ(pool_display.total_pages, 5120u);
  EXPECT_EQ(pool_display.ssd_spill_bytes, 0u);
  EXPECT_TRUE(pool_display.invariants_ok());

  // Tight pool: 4 active slots at seq_len=16 (1 page each), 4 free pages total.
  // Banker can safely approve up to 16 steps (seq 17..32), NOT 17 (seq 33).
  KvPagePool tight_pool{};
  tight_pool.initialize_explicit_pages(8u, kSafeCapDisplayMib, 1024u * 1024u, 16u);

  RequestSlotState slots[kMaxConcurrentRequests]{};
  SlotCheckpoint checkpoints[kMaxConcurrentRequests]{};
  for (uint32_t s = 0u; s < kMaxConcurrentRequests; ++s) {
    slots[s].reset_slot();
  }

  uint16_t mask = 0u;
  for (uint8_t i = 0u; i < 4u; ++i) {
    const uint8_t s = static_cast<uint8_t>(i * 3u); // slots 0, 3, 6, 9
    mask = static_cast<uint16_t>(mask | (1u << s));
    slots[s].active = 1u;
    slots[s].generation = 1u;
    slots[s].request_handle_key = make_request_handle_key(1u, s);
    slots[s].seq_len = 16u;
    slots[s].max_gen_len = 64u;
    slots[s].page_count = 1u;
    slots[s].reserved_page_count = 1u;
    uint32_t pid = kInvalidPageId;
    EXPECT_TRUE(tight_pool.allocate_one(pid, false));
    slots[s].page_ids[0] = pid;
  }
  EXPECT_EQ(tight_pool.free_count, 4u);

  const CompactBatchMap map = compact_active_slots(slots, mask);
  const uint32_t safe_steps = compute_safe_burst_steps(slots, map, tight_pool, 32u);
  EXPECT_EQ(safe_steps, 16u);

  BurstControlBlock ctrl{};
  BurstOutputRing ring{};
  ring.reset();
  EXPECT_TRUE(reserve_burst_pages(slots, map, tight_pool, safe_steps, checkpoints, ctrl, ring));
  EXPECT_EQ(tight_pool.free_count, 0u);
  EXPECT_EQ(tight_pool.reserved_count, 4u);
  EXPECT_TRUE(tight_pool.invariants_ok());

  constexpr uint32_t kVocab = 32u;
  std::vector<float> logits(4u * kVocab, 0.0f);
  for (uint32_t step = 0u; step < 6u; ++step) {
    std::fill(logits.begin(), logits.end(), 0.1f);
    for (uint32_t r = 0u; r < 4u; ++r) {
      logits[r * kVocab + ((step + r + 5u) % kVocab)] = 5.0f;
    }
    if (step == 5u) {
      logits[2u * kVocab + 7u] = std::numeric_limits<float>::quiet_NaN();
    }
    const bool cont = autonomous_decode_loop_step(slots, map, ctrl, ring, logits.data(), kVocab, step);
    if (step < 5u) {
      EXPECT_TRUE(cont);
    } else {
      EXPECT_TRUE(!cont);
      EXPECT_EQ(ctrl.stop_reason, BurstStopReason::DeviceError);
      EXPECT_EQ(ctrl.fault_code, 0xE004u);
    }
  }

  const uint32_t rolled_back = rollback_on_fault(slots, map, checkpoints, tight_pool, ctrl, ring);
  EXPECT_EQ(rolled_back, 4u);
  EXPECT_EQ(tight_pool.free_count, 4u);
  EXPECT_EQ(tight_pool.reserved_count, 0u);
  EXPECT_EQ(tight_pool.allocated_count, 4u);
  EXPECT_EQ(tight_pool.ssd_spill_bytes, 0u);
  EXPECT_TRUE(tight_pool.invariants_ok());
  EXPECT_EQ(ring.write_cursor, 0u);

  for (uint16_t r = 0u; r < map.active_count; ++r) {
    const uint8_t s = map.row_slots[r];
    EXPECT_EQ(slots[s].seq_len, 16u);
    EXPECT_EQ(slots[s].generated_tokens, 0u);
    EXPECT_EQ(slots[s].page_count, 1u);
    EXPECT_EQ(slots[s].reserved_page_count, 1u);
  }

  // Zero free pages -> safe_steps == 0 (strict 0-SSD spill)
  std::vector<uint32_t> drained;
  while (tight_pool.free_count > 0u) {
    uint32_t p = kInvalidPageId;
    EXPECT_TRUE(tight_pool.allocate_one(p, false));
    drained.push_back(p);
  }
  EXPECT_EQ(compute_safe_burst_steps(slots, map, tight_pool, 16u), 0u);
  EXPECT_EQ(tight_pool.ssd_spill_bytes, 0u);
}

// ----------------------------------------------------------------------------
// Multi-Request Episode Runner (Burst vs Host-Driven Step-by-Step Parity)
// ----------------------------------------------------------------------------
void run_episode_and_verify_parity(const std::vector<RequestSpec>& specs,
                                   uint32_t target_burst_steps,
                                   uint32_t pool_pages,
                                   bool inject_mid_burst_fault,
                                   EpisodeMetrics& metrics) {
  constexpr uint32_t kVocab = 64u;
  constexpr uint32_t kTokensPerPage = 16u;

  // 1. Host-Driven 1-Step Reference Baseline
  std::array<std::vector<int32_t>, kMaxConcurrentRequests> ref_tokens{};
  {
    RequestSlotState ref_slots[kMaxConcurrentRequests]{};
    for (uint32_t s = 0u; s < kMaxConcurrentRequests; ++s) {
      ref_slots[s].reset_slot();
    }

    uint16_t active_mask = 0u;
    std::array<RequestSpec, kMaxConcurrentRequests> spec_by_slot{};
    for (const auto& sp : specs) {
      spec_by_slot[sp.slot_id] = sp;
      active_mask = static_cast<uint16_t>(active_mask | (1u << sp.slot_id));
      auto& st = ref_slots[sp.slot_id];
      st.active = 1u;
      st.generation = sp.generation;
      st.request_handle_key = make_request_handle_key(sp.generation, sp.slot_id);
      st.seq_len = sp.prompt_len;
      st.max_gen_len = sp.max_gen_len;
      st.current_token = sp.initial_token;
      st.eos_token_id = sp.eos_token_id;
      st.stop_token_count = 1u;
      st.stop_tokens[0] = sp.stop_token_id;
    }

    std::vector<float> logits(kVocab, 0.0f);
    while (active_mask != 0u) {
      metrics.baseline_host_epochs += 1u;
      for (uint8_t s = 0u; s < kMaxConcurrentRequests; ++s) {
        const uint16_t bit = static_cast<uint16_t>(1u << s);
        if ((active_mask & bit) == 0u) {
          continue;
        }
        auto& st = ref_slots[s];
        const auto& sp = spec_by_slot[s];
        fill_deterministic_logits(sp.seed, st.seq_len, st.current_token,
                                  sp.eos_token_id, sp.stop_token_id,
                                  sp.forced_eos_step, sp.forced_stop_step,
                                  st.generated_tokens, kVocab, logits.data());
        int32_t tok = -1;
        EXPECT_TRUE(deterministic_argmax_row(logits.data(), kVocab, tok));
        st.current_token = tok;
        st.seq_len += 1u;
        st.generated_tokens += 1u;
        ref_tokens[s].push_back(tok);

        if (tok == st.eos_token_id ||
            slot_matches_stop_token(st, tok) ||
            st.generated_tokens >= st.max_gen_len) {
          st.finished = 1u;
          st.active = 0u;
          active_mask = static_cast<uint16_t>(active_mask & ~bit);
        }
      }
    }
  }

  // 2. Phase 2 Autonomous Multi-Step Burst Loop
  std::array<std::vector<int32_t>, kMaxConcurrentRequests> burst_tokens{};
  KvPagePool pool{};
  pool.initialize_explicit_pages(pool_pages, kSafeCapHeadlessMib, 1024u * 1024u, kTokensPerPage);

  RequestSlotState slots[kMaxConcurrentRequests]{};
  SlotCheckpoint checkpoints[kMaxConcurrentRequests]{};
  for (uint32_t s = 0u; s < kMaxConcurrentRequests; ++s) {
    slots[s].reset_slot();
  }

  uint16_t active_mask = 0u;
  std::array<RequestSpec, kMaxConcurrentRequests> spec_by_slot{};
  for (const auto& sp : specs) {
    spec_by_slot[sp.slot_id] = sp;
    active_mask = static_cast<uint16_t>(active_mask | (1u << sp.slot_id));
    auto& st = slots[sp.slot_id];
    st.active = 1u;
    st.generation = sp.generation;
    st.request_handle_key = make_request_handle_key(sp.generation, sp.slot_id);
    st.seq_len = sp.prompt_len;
    st.max_gen_len = sp.max_gen_len;
    st.current_token = sp.initial_token;
    st.eos_token_id = sp.eos_token_id;
    st.stop_token_count = 1u;
    st.stop_tokens[0] = sp.stop_token_id;

    const uint32_t init_pages = pages_required_for_seq_len(sp.prompt_len, kTokensPerPage);
    st.page_count = init_pages;
    st.reserved_page_count = init_pages;
    for (uint32_t p = 0u; p < init_pages; ++p) {
      uint32_t pid = kInvalidPageId;
      EXPECT_TRUE(pool.allocate_one(pid, false));
      st.page_ids[p] = pid;
    }
  }

  BurstOutputRing ring{};
  ring.reset();
  uint32_t epoch_id = 0u;
  bool fault_already_injected = false;
  std::vector<float> batch_logits(kMaxConcurrentRequests * kVocab, 0.0f);

  while (active_mask != 0u) {
    const CompactBatchMap map = compact_active_slots(slots, active_mask);
    EXPECT_TRUE(map.active_count > 0u);
    EXPECT_TRUE(batch_pages_disjoint(slots, map));

    const uint32_t safe_steps =
        compute_safe_burst_steps(slots, map, pool, target_burst_steps);
    EXPECT_TRUE(safe_steps >= 1u);
    if (safe_steps < target_burst_steps) {
      metrics.kv_cap_clamps += 1u;
    }

    BurstControlBlock ctrl{};
    ctrl.epoch_id = ++epoch_id;
    EXPECT_TRUE(reserve_burst_pages(slots, map, pool, safe_steps, checkpoints, ctrl, ring));
    EXPECT_TRUE(pool.invariants_ok());

    metrics.burst_host_epochs += 1u;

    const bool trigger_fault_this_epoch =
        inject_mid_burst_fault && !fault_already_injected && (safe_steps >= 2u);
    const uint32_t fault_step = trigger_fault_this_epoch ? 1u : 0xFFFFFFFFu;

    bool faulted = false;
    for (uint32_t step = 0u; step < ctrl.planned_burst_steps; ++step) {
      for (uint16_t r = 0u; r < map.active_count; ++r) {
        const uint8_t s = map.row_slots[r];
        const auto& st = slots[s];
        const auto& sp = spec_by_slot[s];
        fill_deterministic_logits(sp.seed, st.seq_len, st.current_token,
                                  sp.eos_token_id, sp.stop_token_id,
                                  sp.forced_eos_step, sp.forced_stop_step,
                                  st.generated_tokens, kVocab,
                                  batch_logits.data() + static_cast<size_t>(r) * kVocab);
      }

      const bool cont = autonomous_decode_loop_step(
          slots, map, ctrl, ring, batch_logits.data(), kVocab, step,
          /*inject_device_fault=*/(step == fault_step));
      if (ctrl.stop_reason == BurstStopReason::DeviceError) {
        faulted = true;
        break;
      }
      if (!cont) {
        break;
      }
    }

    if (faulted) {
      fault_already_injected = true;
      rollback_on_fault(slots, map, checkpoints, pool, ctrl, ring);
      metrics.fault_rollbacks += 1u;
      EXPECT_EQ(pool.reserved_count, 0u);
      EXPECT_TRUE(pool.invariants_ok());
      continue;
    }

    const uint32_t trimmed = trim_unused_kv_pages(slots, map, checkpoints, pool, ctrl, ring);
    metrics.pages_trimmed += trimmed;
    EXPECT_EQ(pool.reserved_count, 0u);
    EXPECT_TRUE(pool.invariants_ok());

    for (uint32_t cur = ring.epoch_start_cursor; cur < ring.committed_cursor; ++cur) {
      const OutputRingEntry& e = ring.entries[cur & kOutputRingMask];
      EXPECT_EQ(e.epoch_id, ctrl.epoch_id);
      burst_tokens[e.physical_slot].push_back(e.token_id);
      metrics.tokens_generated += 1u;
    }

    for (uint16_t r = 0u; r < map.active_count; ++r) {
      const uint8_t s = map.row_slots[r];
      auto& st = slots[s];
      if (st.finished != 0u) {
        for (uint32_t p = 0u; p < st.page_count; ++p) {
          EXPECT_TRUE(pool.release_one(st.page_ids[p], false));
          st.page_ids[p] = kInvalidPageId;
        }
        st.page_count = 0u;
        st.reserved_page_count = 0u;
        st.active = 0u;
        active_mask = static_cast<uint16_t>(active_mask & ~(1u << s));
        metrics.requests_completed += 1u;
      }
    }
    EXPECT_TRUE(pool.invariants_ok());
  }

  // Zero leaked KV pages invariant after episode completes
  EXPECT_EQ(pool.free_count, pool.total_pages);
  EXPECT_EQ(pool.allocated_count, 0u);
  EXPECT_EQ(pool.reserved_count, 0u);
  EXPECT_EQ(pool.ssd_spill_bytes, 0u);
  EXPECT_TRUE(pool.invariants_ok());

  // Track A Parity Verification: Delta-KLD = 0.0 across every request
  for (const auto& sp : specs) {
    const double kld = compute_token_parity_delta_kld(
        burst_tokens[sp.slot_id], ref_tokens[sp.slot_id]);
    if (kld != 0.0) {
      metrics.token_mismatches += 1u;
      metrics.max_delta_kld = std::max(metrics.max_delta_kld, kld);
    }
    EXPECT_EQ(kld, 0.0);
  }
}

std::vector<RequestSpec> make_random_specs(std::mt19937_64& rng,
                                           uint32_t concurrency,
                                           bool sparse_holes,
                                           uint32_t episode_idx) {
  std::vector<uint8_t> available_slots(kMaxConcurrentRequests);
  for (uint8_t s = 0u; s < kMaxConcurrentRequests; ++s) {
    available_slots[s] = s;
  }
  if (sparse_holes) {
    std::shuffle(available_slots.begin(), available_slots.end(), rng);
  }

  std::vector<RequestSpec> specs;
  specs.reserve(concurrency);
  for (uint32_t i = 0u; i < concurrency; ++i) {
    RequestSpec sp{};
    sp.slot_id = available_slots[i];
    sp.generation = 1u + (episode_idx % 1000u) + i;
    sp.seed = rng();
    sp.prompt_len = 8u + static_cast<uint32_t>(rng() % 25u);  // 8..32
    sp.max_gen_len = 12u + static_cast<uint32_t>(rng() % 53u); // 12..64
    sp.initial_token = 4 + static_cast<int32_t>(rng() % 50u);
    sp.eos_token_id = 2;
    sp.stop_token_id = 3;

    const uint32_t stop_mode = static_cast<uint32_t>(rng() % 4u);
    if (stop_mode == 0u) {
      sp.forced_eos_step = 1u + static_cast<uint32_t>(rng() % sp.max_gen_len);
    } else if (stop_mode == 1u) {
      sp.forced_stop_step = 1u + static_cast<uint32_t>(rng() % sp.max_gen_len);
    }
    specs.push_back(sp);
  }
  return specs;
}

uint32_t compute_exact_max_needed_pages(const std::vector<RequestSpec>& specs,
                                        uint32_t tokens_per_page) noexcept {
  uint32_t total = 0u;
  for (const auto& sp : specs) {
    uint32_t eff_gen = sp.max_gen_len;
    if (sp.forced_eos_step > 0u) eff_gen = std::min(eff_gen, sp.forced_eos_step);
    if (sp.forced_stop_step > 0u) eff_gen = std::min(eff_gen, sp.forced_stop_step);
    total += pages_required_for_seq_len(sp.prompt_len + eff_gen, tokens_per_page);
  }
  return total;
}

} // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();

  test_invariants_and_env();
  test_compaction_and_disjoint_ownership();
  test_banker_clamping_and_fault_rollback();

  std::mt19937_64 rng(0x57A7A7800ULL);

  EpisodeMetrics m_c1{}, m_c4{}, m_c16{}, m_mixed{};

  // 300 episodes at c = 1 (alternating batch=16 and serve=8)
  for (uint32_t ep = 0u; ep < 300u; ++ep) {
    const uint32_t burst = (ep % 2u == 0u) ? kDefaultBatchBurstSteps : kDefaultServeBurstSteps;
    auto specs = make_random_specs(rng, 1u, /*sparse_holes=*/true, ep);
    run_episode_and_verify_parity(specs, burst, /*pool_pages=*/64u,
                                  /*inject_mid_burst_fault=*/(ep % 10u == 0u), m_c1);
  }

  // 300 episodes at c = 4 with sparse slot holes
  for (uint32_t ep = 0u; ep < 300u; ++ep) {
    const uint32_t burst = (ep % 2u == 0u) ? kDefaultBatchBurstSteps : kDefaultServeBurstSteps;
    auto specs = make_random_specs(rng, 4u, /*sparse_holes=*/true, ep + 300u);
    run_episode_and_verify_parity(specs, burst, /*pool_pages=*/128u,
                                  /*inject_mid_burst_fault=*/(ep % 10u == 0u), m_c4);
  }

  // 300 episodes at c = 16 (full concurrency + tight KV cap clamping on half)
  for (uint32_t ep = 0u; ep < 300u; ++ep) {
    const uint32_t burst = (ep % 2u == 0u) ? 32u : kDefaultBatchBurstSteps;
    auto specs = make_random_specs(rng, 16u, /*sparse_holes=*/false, ep + 600u);
    // Exact tight cap: just enough to finish all requests, forcing Banker clamping
    // during 32-step pre-reservations without ever stalling or spilling to SSD.
    const uint32_t tight_pages = compute_exact_max_needed_pages(specs, 16u);
    const uint32_t pool_pages = (ep % 2u == 0u) ? tight_pages : 512u;
    run_episode_and_verify_parity(specs, burst, pool_pages,
                                  /*inject_mid_burst_fault=*/(ep % 10u == 0u), m_c16);
  }

  // 300 episodes at random c = 1..16, random burst = 1..32, sparse holes + faults
  for (uint32_t ep = 0u; ep < 300u; ++ep) {
    const uint32_t c = 1u + static_cast<uint32_t>(rng() % kMaxConcurrentRequests);
    const uint32_t burst = 1u + static_cast<uint32_t>(rng() % kMaxBurstSteps);
    auto specs = make_random_specs(rng, c, /*sparse_holes=*/true, ep + 900u);
    run_episode_and_verify_parity(specs, burst, /*pool_pages=*/256u,
                                  /*inject_mid_burst_fault=*/(ep % 5u == 0u), m_mixed);
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  const uint64_t total_episodes = 1200u;
  const uint64_t total_requests =
      m_c1.requests_completed + m_c4.requests_completed +
      m_c16.requests_completed + m_mixed.requests_completed;
  const uint64_t total_tokens =
      m_c1.tokens_generated + m_c4.tokens_generated +
      m_c16.tokens_generated + m_mixed.tokens_generated;
  const uint64_t total_burst_epochs =
      m_c1.burst_host_epochs + m_c4.burst_host_epochs +
      m_c16.burst_host_epochs + m_mixed.burst_host_epochs;
  const uint64_t total_baseline_epochs =
      m_c1.baseline_host_epochs + m_c4.baseline_host_epochs +
      m_c16.baseline_host_epochs + m_mixed.baseline_host_epochs;
  const uint64_t total_rollbacks =
      m_c1.fault_rollbacks + m_c4.fault_rollbacks +
      m_c16.fault_rollbacks + m_mixed.fault_rollbacks;
  const uint64_t total_clamps =
      m_c1.kv_cap_clamps + m_c4.kv_cap_clamps +
      m_c16.kv_cap_clamps + m_mixed.kv_cap_clamps;
  const uint64_t total_trimmed =
      m_c1.pages_trimmed + m_c4.pages_trimmed +
      m_c16.pages_trimmed + m_mixed.pages_trimmed;
  const uint64_t total_mismatches =
      m_c1.token_mismatches + m_c4.token_mismatches +
      m_c16.token_mismatches + m_mixed.token_mismatches;

  auto print_bucket = [](const char* label, const EpisodeMetrics& m) {
    const uint64_t saved = (m.baseline_host_epochs > m.burst_host_epochs)
                               ? (m.baseline_host_epochs - m.burst_host_epochs)
                               : 0u;
    const double ratio = (m.burst_host_epochs > 0u)
                             ? static_cast<double>(m.baseline_host_epochs) /
                                   static_cast<double>(m.burst_host_epochs)
                             : 0.0;
    const double pct = (m.baseline_host_epochs > 0u)
                           ? 100.0 * static_cast<double>(saved) /
                                 static_cast<double>(m.baseline_host_epochs)
                           : 0.0;
    std::printf(
        "  %-14s | reqs=%4llu | toks=%6llu | host_epochs: %5llu -> %4llu "
        "(saved=%5llu, %.2fx, -%.2f%%) | rollbacks=%2llu | clamps=%3llu | trimmed=%5llu | delta_kld=%.1f\n",
        label,
        static_cast<unsigned long long>(m.requests_completed),
        static_cast<unsigned long long>(m.tokens_generated),
        static_cast<unsigned long long>(m.baseline_host_epochs),
        static_cast<unsigned long long>(m.burst_host_epochs),
        static_cast<unsigned long long>(saved),
        ratio,
        pct,
        static_cast<unsigned long long>(m.fault_rollbacks),
        static_cast<unsigned long long>(m.kv_cap_clamps),
        static_cast<unsigned long long>(m.pages_trimmed),
        m.max_delta_kld);
  };

  const uint64_t total_saved = total_baseline_epochs - total_burst_epochs;
  const double total_ratio =
      static_cast<double>(total_baseline_epochs) / static_cast<double>(total_burst_epochs);
  const double total_pct =
      100.0 * static_cast<double>(total_saved) / static_cast<double>(total_baseline_epochs);

  std::printf("=== R24 Phase 2 Lane 05: Autonomous Decode Burst Verification ===\n");
  print_bucket("c=1  (300 ep)", m_c1);
  print_bucket("c=4  (300 ep)", m_c4);
  print_bucket("c=16 (300 ep)", m_c16);
  print_bucket("mix  (300 ep)", m_mixed);
  std::printf("-----------------------------------------------------------------\n");
  std::printf("Total Episodes        : %llu\n", static_cast<unsigned long long>(total_episodes));
  std::printf("Total Requests        : %llu\n", static_cast<unsigned long long>(total_requests));
  std::printf("Total Tokens Generated: %llu\n", static_cast<unsigned long long>(total_tokens));
  std::printf("Baseline Host Epochs  : %llu\n", static_cast<unsigned long long>(total_baseline_epochs));
  std::printf("Burst Host Epochs     : %llu\n", static_cast<unsigned long long>(total_burst_epochs));
  std::printf("Host Roundtrips Saved : %llu (%.2fx reduction, -%.2f%%)\n",
              static_cast<unsigned long long>(total_saved), total_ratio, total_pct);
  std::printf("Fault Rollbacks       : %llu (0 leaked pages)\n",
              static_cast<unsigned long long>(total_rollbacks));
  std::printf("KV Cap Clamps         : %llu (0 SSD spill)\n",
              static_cast<unsigned long long>(total_clamps));
  std::printf("Unused Pages Trimmed  : %llu\n", static_cast<unsigned long long>(total_trimmed));
  std::printf("Track A Parity        : Delta-KLD = 0.0 (%llu mismatches)\n",
              static_cast<unsigned long long>(total_mismatches));
  std::printf("Elapsed Time          : %.2f ms\n", elapsed_ms);

  if (g_failures != 0) {
    std::fprintf(stderr, "RESULT: FAILED (%d assertion failures)\n", g_failures);
    return 1;
  }
  std::printf("RESULT: ALL TESTS PASS (0 failures)\n");
  return 0;
}
