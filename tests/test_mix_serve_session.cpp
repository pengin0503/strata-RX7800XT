#include "engine/src/mix/mix_serve_session.hpp"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using strata::mix::CoalesceResult;
using strata::mix::GdnTurnCheckpoint;
using strata::mix::GdnTurnCheckpointRing;
using strata::mix::MixServeSession;
using strata::mix::PlacedTensor;
using strata::mix::ResumeAction;
using strata::mix::ResumePlan;
using strata::mix::StartupSlabCoalescer;
using strata::mix::StrictResumePlanner;
using strata::mix::TensorUploadDesc;

std::vector<std::uint8_t> make_pattern(std::size_t size, std::uint8_t seed) {
  std::vector<std::uint8_t> buf(size);
  for (std::size_t i = 0; i < size; ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 31U) & 0xFFU);
  }
  return buf;
}

void test_strict_resume_prefix_extension() {
  // Cold start
  {
    const std::vector<std::int32_t> cached;
    const std::vector<std::int32_t> req = {10, 20, 30};
    const ResumePlan plan = StrictResumePlanner::plan(cached, req);
    assert(plan.action == ResumeAction::ColdPrefill);
    assert(plan.common_prefix_len == 0);
    assert(plan.resume_token_pos == 0);
    assert(plan.tokens_to_prefill == 3);
    assert(!plan.strict_divergence_rejected);
    assert(plan.rollback_checkpoint == nullptr);
  }

  // Exact match (zero delta prefill)
  {
    const std::vector<std::int32_t> cached = {1, 2, 3, 4};
    const std::vector<std::int32_t> req = {1, 2, 3, 4};
    const ResumePlan plan = StrictResumePlanner::plan(cached, req);
    assert(plan.action == ResumeAction::ResumeLive);
    assert(plan.common_prefix_len == 4);
    assert(plan.resume_token_pos == 4);
    assert(plan.tokens_to_prefill == 0);
    assert(!plan.strict_divergence_rejected);
  }

  // Strict RESUME n prefix extension
  {
    const std::vector<std::int32_t> cached = {1, 2, 3, 4};
    const std::vector<std::int32_t> req = {1, 2, 3, 4, 5, 6, 7};
    const ResumePlan plan = StrictResumePlanner::plan(cached, req);
    assert(plan.action == ResumeAction::ResumeLive);
    assert(plan.common_prefix_len == 4);
    assert(plan.resume_token_pos == 4);
    assert(plan.tokens_to_prefill == 3);
    assert(!plan.strict_divergence_rejected);
  }

  // Divergence without checkpoint must reject live reuse
  {
    const std::vector<std::int32_t> cached = {1, 2, 3, 4, 5};
    const std::vector<std::int32_t> req = {1, 2, 3, 99, 100};
    const ResumePlan plan = StrictResumePlanner::plan(cached, req);
    assert(plan.action == ResumeAction::ResetFullPrefill);
    assert(plan.common_prefix_len == 3);
    assert(plan.resume_token_pos == 0);
    assert(plan.tokens_to_prefill == 5);
    assert(plan.strict_divergence_rejected);
    assert(plan.rollback_checkpoint == nullptr);
  }

  // Truncation without checkpoint must also reject live reuse
  {
    const std::vector<std::int32_t> cached = {1, 2, 3, 4, 5};
    const std::vector<std::int32_t> req = {1, 2, 3};
    const ResumePlan plan = StrictResumePlanner::plan(cached, req);
    assert(plan.action == ResumeAction::ResetFullPrefill);
    assert(plan.common_prefix_len == 3);
    assert(plan.resume_token_pos == 0);
    assert(plan.tokens_to_prefill == 3);
    assert(plan.strict_divergence_rejected);
  }

  std::cout << "[PASS] test_strict_resume_prefix_extension\n";
}

void test_gdn_checkpoint_rollback_and_session() {
  // Verify default architectural constants
  {
    GdnTurnCheckpointRing default_ring;
    assert(strata::mix::kDefaultGdnLayers == 30);
    assert(default_ring.max_turns() == 10);
    assert(default_ring.max_ram_bytes() == 614ULL * 1024ULL * 1024ULL);
    assert(strata::mix::kDefaultGdnTurnBytes * 10ULL <=
           default_ring.max_ram_bytes());
  }

  MixServeSession session(/*max_checkpoint_turns=*/10,
                          /*max_checkpoint_ram_bytes=*/4096);

  // Turn 1: tokens [1..4]
  const std::vector<std::int32_t> t1 = {1, 2, 3, 4};
  const auto snap1 = make_pattern(64, 0x11);
  assert(session.plan_request(t1).action == ResumeAction::ColdPrefill);
  assert(session.commit_turn(1, t1, snap1));

  // Turn 2: prefix extension [1..8]
  const std::vector<std::int32_t> t2 = {1, 2, 3, 4, 5, 6, 7, 8};
  const auto snap2 = make_pattern(64, 0x22);
  {
    const ResumePlan p = session.plan_request(t2);
    assert(p.action == ResumeAction::ResumeLive);
    assert(p.resume_token_pos == 4);
    assert(p.tokens_to_prefill == 4);
  }
  assert(session.commit_turn(2, t2, snap2));

  // Turn 3: prefix extension [1..12]
  const std::vector<std::int32_t> t3 = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
  const auto snap3 = make_pattern(64, 0x33);
  assert(session.commit_turn(3, t3, snap3));

  // Edit / regenerate after token 9 (common prefix = 9):
  // Must roll back to Turn 2 checkpoint at token_pos = 8 (largest <= 9).
  {
    const std::vector<std::int32_t> edited = {1, 2, 3, 4, 5, 6, 7, 8, 9, 999};
    const ResumePlan p = session.plan_request(edited);
    assert(p.action == ResumeAction::RollbackAndResume);
    assert(p.common_prefix_len == 9);
    assert(p.resume_token_pos == 8);
    assert(p.tokens_to_prefill == 2);
    assert(!p.strict_divergence_rejected);
    assert(p.rollback_checkpoint != nullptr);
    assert(p.rollback_checkpoint->turn_id == 2);
    assert(p.rollback_checkpoint->state_bytes == snap2);
  }

  // Edit before earliest checkpoint (common prefix = 2 < 4):
  // Must reject live reuse and reset to full prefill.
  {
    const std::vector<std::int32_t> early_edit = {1, 2, 777, 888};
    const ResumePlan p = session.plan_request(early_edit);
    assert(p.action == ResumeAction::ResetFullPrefill);
    assert(p.common_prefix_len == 2);
    assert(p.resume_token_pos == 0);
    assert(p.tokens_to_prefill == 4);
    assert(p.strict_divergence_rejected);
    assert(p.rollback_checkpoint == nullptr);
  }

  std::cout << "[PASS] test_gdn_checkpoint_rollback_and_session\n";
}

void test_gdn_checkpoint_ram_cap_eviction() {
  // Ring allows up to 10 turns, but RAM cap is strictly 300 bytes (fits 3 x 100B turns).
  GdnTurnCheckpointRing ring(/*max_turns=*/10, /*max_ram_bytes=*/300);

  for (std::uint64_t turn = 1; turn <= 5; ++turn) {
    assert(ring.save_turn(turn, static_cast<std::size_t>(turn * 10),
                          make_pattern(100, static_cast<std::uint8_t>(turn))));
    assert(ring.current_ram_bytes() <= 300);
  }

  // Oldest 2 turns (turn 1 and turn 2) must have been evicted; turns 3, 4, 5 remain.
  assert(ring.size() == 3);
  assert(ring.current_ram_bytes() == 300);
  assert(ring.evicted_count() == 2);
  assert(ring.find_by_turn_id(1) == nullptr);
  assert(ring.find_by_turn_id(2) == nullptr);
  assert(ring.find_by_turn_id(3) != nullptr);
  assert(ring.find_by_turn_id(4) != nullptr);
  assert(ring.find_by_turn_id(5) != nullptr);

  // Oversized turn (> max_ram_bytes) must fail cleanly without disturbing existing ring.
  assert(!ring.save_turn(6, 60, make_pattern(301, 0x99)));
  assert(ring.size() == 3);
  assert(ring.current_ram_bytes() == 300);
  assert(ring.find_by_turn_id(3) != nullptr);

  // Turn-count cap eviction test: max_turns = 2, large RAM cap.
  GdnTurnCheckpointRing count_ring(/*max_turns=*/2, /*max_ram_bytes=*/4096);
  assert(count_ring.save_turn(1, 10, make_pattern(32, 1)));
  assert(count_ring.save_turn(2, 20, make_pattern(32, 2)));
  assert(count_ring.save_turn(3, 30, make_pattern(32, 3)));
  assert(count_ring.size() == 2);
  assert(count_ring.evicted_count() == 1);
  assert(count_ring.find_by_turn_id(1) == nullptr);
  assert(count_ring.find_by_turn_id(2) != nullptr);
  assert(count_ring.find_by_turn_id(3) != nullptr);

  // Updating an existing turn_id replaces in-place without RAM drift.
  assert(count_ring.save_turn(2, 25, make_pattern(48, 4)));
  assert(count_ring.size() == 2);
  assert(count_ring.current_ram_bytes() == 80);
  assert(count_ring.find_by_turn_id(2)->token_pos == 25);

  std::cout << "[PASS] test_gdn_checkpoint_ram_cap_eviction\n";
}

void test_startup_slab_coalescer_20480_to_40() {
  constexpr std::uint32_t kNumLayers = 40;
  constexpr std::size_t kTensorsPerLayer = 512;
  constexpr std::size_t kTotalTensors = kNumLayers * kTensorsPerLayer;  // 20,480
  constexpr std::size_t kAlignment = 256;

  // Create deterministic host payloads of varying unaligned sizes (17..144 bytes).
  std::vector<std::vector<std::uint8_t>> host_payloads;
  host_payloads.reserve(kTotalTensors);
  std::vector<TensorUploadDesc> uploads;
  uploads.reserve(kTotalTensors);

  for (std::size_t i = 0; i < kTotalTensors; ++i) {
    const std::uint32_t layer = static_cast<std::uint32_t>(i % kNumLayers);
    const std::size_t sz = 17 + (i % 128);
    host_payloads.push_back(
        make_pattern(sz, static_cast<std::uint8_t>((i * 13U) & 0xFFU)));
    uploads.push_back(TensorUploadDesc{
        /*tensor_id=*/static_cast<std::uint64_t>(i),
        /*layer_index=*/layer,
        /*size_bytes=*/sz,
        /*host_ptr=*/host_payloads.back().data(),
    });
  }

  StartupSlabCoalescer coalescer(kNumLayers, kAlignment);
  const CoalesceResult result = coalescer.coalesce(uploads, /*pack_buffers=*/true);

  assert(result.input_copy_calls == 20480);
  assert(result.coalesced_copy_calls == 40);
  assert(result.slabs.size() == 40);
  assert(result.reduction_factor > 500.0);
  assert(result.placements.size() == kTotalTensors);

  // Verify slab layer ordering, alignment, and non-overlapping ranges.
  for (std::size_t s = 0; s < result.slabs.size(); ++s) {
    const auto& slab = result.slabs[s];
    assert(slab.layer_index == s);
    assert(slab.tensors.size() == kTensorsPerLayer);
    assert(slab.total_bytes % kAlignment == 0);
    assert(slab.host_slab_buffer.size() == slab.total_bytes);

    std::size_t prev_end = 0;
    for (const auto& pt : slab.tensors) {
      assert(pt.offset_bytes % kAlignment == 0);
      assert(pt.offset_bytes >= prev_end);
      assert(pt.offset_bytes + pt.size_bytes <= slab.total_bytes);
      prev_end = pt.offset_bytes + pt.size_bytes;
    }
  }

  // Verify byte-exact offset reconstruction for all 20,480 tensors.
  for (std::size_t i = 0; i < kTotalTensors; ++i) {
    const PlacedTensor& pt = result.placements[i];
    assert(pt.tensor_id == i);
    assert(pt.layer_index == i % kNumLayers);
    assert(pt.size_bytes == host_payloads[i].size());
    const auto& slab = result.slabs[pt.slab_index];
    assert(slab.layer_index == pt.layer_index);
    const int cmp = std::memcmp(
        slab.host_slab_buffer.data() + pt.offset_bytes,
        host_payloads[i].data(),
        pt.size_bytes);
    assert(cmp == 0);
  }

  // Sparse layers produce <= 40 slabs and out-of-range layer throws.
  {
    const std::vector<std::uint8_t> a = {1, 2, 3};
    const std::vector<std::uint8_t> b = {4, 5, 6, 7};
    const std::vector<TensorUploadDesc> sparse = {
        {100, 3, a.size(), a.data()},
        {101, 39, b.size(), b.data()},
    };
    const CoalesceResult sparse_res = coalescer.coalesce(sparse, true);
    assert(sparse_res.slabs.size() == 2);
    assert(sparse_res.slabs[0].layer_index == 3);
    assert(sparse_res.slabs[1].layer_index == 39);

    bool threw = false;
    try {
      const std::vector<TensorUploadDesc> bad = {{200, 40, a.size(), a.data()}};
      (void)coalescer.coalesce(bad, false);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    assert(threw);
  }

  std::cout << "[PASS] test_startup_slab_coalescer_20480_to_40 "
            << "(reduction=" << result.reduction_factor << "x)\n";
}

}  // namespace

int main() {
    // Zero must have defined behavior as in C++20 countr_zero; C++17 must compile.
    if (strata::mix::serve_detail::ctz32(0u) != 32u) return 1;
    for (unsigned i = 0; i < 32u; ++i) {
        if (strata::mix::serve_detail::ctz32(1u << i) != i ||
            strata::mix::serve_detail::ctz32(~0u << i) != i) return 1;
    }

  test_strict_resume_prefix_extension();
  test_gdn_checkpoint_rollback_and_session();
  test_gdn_checkpoint_ram_cap_eviction();
  test_startup_slab_coalescer_20480_to_40();
  std::cout << "ALL_TESTS_PASSED\n";
  return 0;
}
