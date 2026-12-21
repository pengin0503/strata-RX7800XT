#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <set>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <unistd.h>
#endif

#include "glimmer_w11_qsa_gen_skip_fadvise_gfx1101.hpp"

using namespace strata::glimmer::w11_qsa_gen_skip_fadvise;

namespace {

int g_tests_passed = 0;

void pass(const char* name) {
  ++g_tests_passed;
  std::cout << "[PASS] " << name << "\n";
}

void test_env_gate() {
  // Default (unset) -> ON
  unsetenv(kEnvQsaGenSkipFadvise);
  assert(env_w11_qsa_gen_skip_fadvise_enabled() == true);

  // Empty string -> ON
  setenv(kEnvQsaGenSkipFadvise, "", 1);
  assert(env_w11_qsa_gen_skip_fadvise_enabled() == true);

  // "1" -> ON
  setenv(kEnvQsaGenSkipFadvise, "1", 1);
  assert(env_w11_qsa_gen_skip_fadvise_enabled() == true);

  // "0" -> OFF
  setenv(kEnvQsaGenSkipFadvise, "0", 1);
  assert(env_w11_qsa_gen_skip_fadvise_enabled() == false);

  // "00" (not exact "0") -> ON
  setenv(kEnvQsaGenSkipFadvise, "00", 1);
  assert(env_w11_qsa_gen_skip_fadvise_enabled() == true);

  // Restore unset
  unsetenv(kEnvQsaGenSkipFadvise);
  pass("env_gate");
}

void test_bfe_u32_bucket_host_fallback() {
  assert(bfe_u32_bucket(0b11010110U, 0U, 1U) == 0U);
  assert(bfe_u32_bucket(0b11010110U, 1U, 1U) == 1U);
  assert(bfe_u32_bucket(0b11010110U, 1U, 4U) == 0b1011U);
  assert(bfe_u32_bucket(0xDEADBEEFU, 16U, 16U) == 0xDEADU);
  assert(bfe_u32_bucket(0xFFFFFFFFU, 0U, 32U) == 0xFFFFFFFFU);
  assert(bfe_u32_bucket(0xFFFFFFFFU, 32U, 4U) == 0U);
  assert(bfe_u32_bucket(0xFFFFFFFFU, 0U, 0U) == 0U);
  pass("bfe_u32_bucket_host_fallback");
}

void test_qsa_page_gen_tracker_skip_and_invalidation() {
  QsaPageGenTracker tracker(8U);

  auto always_ok = [](size_t, uint64_t) { return true; };
  auto always_fail = [](size_t, uint64_t) { return false; };

  // Initial upload for slot 0 must happen (uploaded_gen == 0 != slot_gen == 1).
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 1ULL);
  assert(tracker.stats().uploads_skipped == 0ULL);

  // Next 100 unchanged steps must all be skipped.
  for (int i = 0; i < 100; ++i) {
    assert(tracker.needs_upload(0U, true) == false);
    assert(tracker.try_upload(0U, always_ok, true) == true);
  }
  assert(tracker.stats().uploads_performed == 1ULL);
  assert(tracker.stats().uploads_skipped == 100ULL);

  // Growth invalidates cache and triggers exactly 1 upload.
  tracker.on_growth(0U, 16U);
  assert(tracker.slot(0U).last_mutation == PageMutationKind::kGrowth);
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 2ULL);
  // Same page count growth is a no-op.
  tracker.on_growth(0U, 16U);
  assert(tracker.needs_upload(0U, true) == false);

  // Dedup to a new canonical physical page triggers upload.
  tracker.on_dedup(0U, 42ULL);
  assert(tracker.slot(0U).last_mutation == PageMutationKind::kDedup);
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 3ULL);
  // Dedup to same physical page is a no-op.
  tracker.on_dedup(0U, 42ULL);
  assert(tracker.needs_upload(0U, true) == false);

  // CoW split invalidates and forces upload.
  tracker.on_cow(0U, 99ULL);
  assert(tracker.slot(0U).last_mutation == PageMutationKind::kCow);
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 4ULL);

  // Relocation invalidates and forces upload.
  tracker.on_relocation(0U, 128ULL);
  assert(tracker.slot(0U).last_mutation == PageMutationKind::kRelocation);
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 5ULL);

  // Failed upload invalidates uploaded_gen so subsequent attempt MUST retry.
  tracker.on_cow(0U, 200ULL);
  assert(tracker.try_upload(0U, always_fail, true) == false);
  assert(tracker.slot(0U).uploaded_gen == kInvalidGen);
  assert(tracker.slot(0U).last_mutation == PageMutationKind::kUploadFailure);
  assert(tracker.stats().upload_failures == 1ULL);
  assert(tracker.needs_upload(0U, true) == true);
  assert(tracker.try_upload(0U, always_ok, true) == true);
  assert(tracker.stats().uploads_performed == 6ULL);

  // Kill-switch (enabled=false) bypasses skip and forces upload.
  assert(tracker.needs_upload(0U, false) == true);
  assert(tracker.try_upload(0U, always_ok, false) == true);
  assert(tracker.stats().uploads_performed == 7ULL);

  // Verify skip hit rate metric.
  const double hit_rate = tracker.stats().skip_hit_rate();
  assert(hit_rate > 0.90);
  std::cout << "  [INFO] QsaPageGenTracker: requests="
            << tracker.stats().total_upload_requests
            << " skipped=" << tracker.stats().uploads_skipped
            << " performed=" << tracker.stats().uploads_performed
            << " failures=" << tracker.stats().upload_failures
            << " invalidations=" << tracker.stats().invalidations
            << " skip_hit_rate=" << (hit_rate * 100.0) << "%\n";
  pass("qsa_page_gen_tracker_skip_and_invalidation");
}

void test_fixed_lds_qsa_block_merger_gt_196k_parity() {
  // 262,144 tokens (256K > 196K) + 19 tail tokens so both >196K limit and tail
  // block handling are exercised.
  constexpr uint32_t kNumTokens = 262144U + 19U;
  constexpr uint32_t kBlockTokens = 64U;
  constexpr uint32_t kNumRows = 4U;
  // Intentionally larger stride than num_blocks to verify stride preservation.
  constexpr uint32_t kCustomStride = 4200U;

  const uint32_t num_blocks =
      FixedLdsQsaBlockMerger<>::compute_num_blocks(kNumTokens, kBlockTokens);
  assert(kNumTokens > kBitmapLdsTokenLimit);
  assert(num_blocks == 4097U);
  assert(kCustomStride > num_blocks);

  std::mt19937 rng(0x11082026U);
  std::uniform_int_distribution<uint32_t> blk_dist(0U, num_blocks + 32U);  // include OOB blocks

  std::vector<std::vector<std::vector<uint32_t>>> row_sources(kNumRows);
  for (uint32_t r = 0U; r < kNumRows; ++r) {
    row_sources[r].resize(5U);
    for (uint32_t s = 0U; s < 5U; ++s) {
      const size_t n = 150U + (r * 17U) + (s * 11U);
      row_sources[r][s].reserve(n);
      for (size_t i = 0U; i < n; ++i) {
        row_sources[r][s].push_back(blk_dist(rng));
      }
      // Always include first block, bucket boundary blocks, and final tail block.
      row_sources[r][s].push_back(0U);
      row_sources[r][s].push_back(FixedLdsQsaBlockMerger<>::kBucketBlocks - 1U);
      row_sources[r][s].push_back(FixedLdsQsaBlockMerger<>::kBucketBlocks);
      row_sources[r][s].push_back(num_blocks - 1U);  // tail block
    }
  }

  QsaBlockMergeConfig cfg{};
  cfg.num_tokens = kNumTokens;
  cfg.block_tokens = kBlockTokens;
  cfg.num_rows = kNumRows;
  cfg.output_stride = kCustomStride;
  cfg.enabled = true;

  std::vector<uint32_t> out_indices;
  std::vector<uint32_t> out_counts;
  std::vector<uint32_t> out_bucket_counts;

  const QsaBlockMergeStats stats = FixedLdsQsaBlockMerger<>::merge_rows(
      cfg, row_sources, out_indices, out_counts, &out_bucket_counts);

  assert(stats.exceeded_bitmap_lds_limit == true);
  assert(stats.num_blocks == num_blocks);
  assert(stats.num_buckets == 3U);  // ceil(4097 / 2048) == 3
  assert(stats.tail_blocks == 1U);  // 4097 % 2048 == 1
  assert(stats.effective_stride == kCustomStride);
  assert(stats.lds_bucket_bytes == 256ULL);
  assert(stats.scratch_bytes == 0ULL);  // SCR = 0 B

  // Unbounded reference using std::set per row.
  uint32_t ref_total = 0U;
  for (uint32_t r = 0U; r < kNumRows; ++r) {
    std::set<uint32_t> ref_set;
    for (const auto& src : row_sources[r]) {
      for (uint32_t blk : src) {
        if (blk < num_blocks) {
          ref_set.insert(blk);
        }
      }
    }
    const std::vector<uint32_t> ref_vec(ref_set.begin(), ref_set.end());
    assert(out_counts[r] == static_cast<uint32_t>(ref_vec.size()));
    ref_total += static_cast<uint32_t>(ref_vec.size());

    const uint32_t* row_ptr =
        out_indices.data() + static_cast<size_t>(r) * static_cast<size_t>(kCustomStride);
    for (size_t i = 0U; i < ref_vec.size(); ++i) {
      assert(row_ptr[i] == ref_vec[i]);
    }
    // Check padding past row count up to stride remains zeroed.
    for (size_t i = ref_vec.size(); i < kCustomStride; ++i) {
      assert(row_ptr[i] == 0U);
    }

    // Verify per-bucket counts sum to total row count.
    uint32_t bsum = 0U;
    for (uint32_t b = 0U; b < stats.num_buckets; ++b) {
      bsum += out_bucket_counts[static_cast<size_t>(r) * stats.num_buckets + b];
    }
    assert(bsum == out_counts[r]);
  }
  assert(stats.total_selected == ref_total);

  std::cout << "  [INFO] FixedLdsQsaBlockMerger: tokens=" << kNumTokens
            << " blocks=" << stats.num_blocks
            << " buckets=" << stats.num_buckets
            << " tail_blocks=" << stats.tail_blocks
            << " lds_bucket_bytes=" << stats.lds_bucket_bytes
            << " SCR=" << stats.scratch_bytes << " B"
            << " total_selected=" << stats.total_selected << "\n";
  pass("fixed_lds_qsa_block_merger_gt_196k_parity");
}

void test_zero_swap_state_replay_reader_temp_file() {
#ifdef __linux__
  // Create a real temporary file with 1 MiB + 137 bytes (non-multiple chunk size).
  constexpr size_t kFileSize = (1024U * 1024U) + 137U;
  constexpr uint64_t kChunkBytes = 256U * 1024U;

  char tmpl[] = "/tmp/strata_w11_fadvise_XXXXXX";
  const int fd = ::mkstemp(tmpl);
  assert(fd >= 0);

  std::vector<uint8_t> expected(kFileSize);
  for (size_t i = 0U; i < kFileSize; ++i) {
    expected[i] = static_cast<uint8_t>((i * 131U + 17U) & 0xFFU);
  }

  size_t written = 0U;
  while (written < kFileSize) {
    const ssize_t n = ::write(fd, expected.data() + written, kFileSize - written);
    assert(n > 0);
    written += static_cast<size_t>(n);
  }
  assert(::close(fd) == 0);

  ZeroSwapStateReplayReader reader(kChunkBytes);
  std::vector<uint8_t> replayed(kFileSize, 0U);
  const ReplayStats stats = reader.replay_file(
      tmpl,
      [&](uint64_t offset, const uint8_t* data, uint64_t len) {
        std::memcpy(replayed.data() + offset, data, static_cast<size_t>(len));
      },
      /*enabled=*/true);

  assert(stats.io_error == false);
  assert(stats.fadvise_supported == true);
  assert(stats.used_fadvise == true);
  assert(stats.fadvise_errors == 0ULL);
  assert(stats.total_bytes_read == kFileSize);
  assert(stats.fadvise_bytes == kFileSize);
  assert(stats.chunks_read == 5ULL);       // 4 full 256 KiB + 137 B tail
  assert(stats.fadvise_calls == 5ULL);
  assert(stats.peak_chunk_bytes == kChunkBytes);
  assert(std::memcmp(replayed.data(), expected.data(), kFileSize) == 0);

  // Clean up disabled path check as well.
  std::vector<uint8_t> replayed_off(kFileSize, 0U);
  const ReplayStats stats_off = reader.replay_file(
      tmpl,
      [&](uint64_t offset, const uint8_t* data, uint64_t len) {
        std::memcpy(replayed_off.data() + offset, data, static_cast<size_t>(len));
      },
      /*enabled=*/false);
  assert(stats_off.io_error == false);
  assert(stats_off.used_fadvise == false);
  assert(stats_off.fadvise_calls == 0ULL);
  assert(std::memcmp(replayed_off.data(), expected.data(), kFileSize) == 0);

  std::remove(tmpl);
  std::cout << "  [INFO] ZeroSwapStateReplayReader: bytes=" << stats.total_bytes_read
            << " chunks=" << stats.chunks_read
            << " fadvise_calls=" << stats.fadvise_calls
            << " fadvise_errors=" << stats.fadvise_errors
            << " peak_chunk_bytes=" << stats.peak_chunk_bytes << "\n";
#else
  std::cout << "  [SKIP] non-Linux host\n";
#endif
  pass("zero_swap_state_replay_reader_temp_file");
}

}  // namespace

int main() {
  test_env_gate();
  test_bfe_u32_bucket_host_fallback();
  test_qsa_page_gen_tracker_skip_and_invalidation();
  test_fixed_lds_qsa_block_merger_gt_196k_parity();
  test_zero_swap_state_replay_reader_temp_file();
  std::cout << "\nALL " << g_tests_passed
            << " WAVE 11 TRACK 8 TESTS PASSED (SCR = 0 B)\n";
  return 0;
}
