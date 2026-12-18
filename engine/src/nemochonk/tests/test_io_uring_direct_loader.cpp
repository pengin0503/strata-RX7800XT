#include "nemochonk_test_util.hpp"
#include "strata/platform/io_uring_direct_loader.hpp"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <dirent.h>
#include <string>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

using strata::platform::IoBackend;
using strata::platform::IoUringConfig;
using strata::platform::IoUringDirectLoader;
using strata::platform::IoUringStats;
using strata::platform::ReadRequest;
using strata::platform::io_backend_name;

uint8_t pattern_byte(uint64_t idx) noexcept {
  uint64_t x = idx ^ 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
  x = x ^ (x >> 31U);
  return static_cast<uint8_t>(x & 0xFFULL);
}

struct ScopedTempFile {
  std::string path;

  explicit ScopedTempFile(std::string p) : path(std::move(p)) {}
  ~ScopedTempFile() {
    if (!path.empty()) {
      (void)::unlink(path.c_str());
    }
  }

  ScopedTempFile(const ScopedTempFile&) = delete;
  ScopedTempFile& operator=(const ScopedTempFile&) = delete;
};

void write_pattern_file(const std::string& path, size_t total_bytes) {
  std::vector<uint8_t> data(total_bytes);
  for (size_t i = 0; i < total_bytes; ++i) {
    data[i] = pattern_byte(static_cast<uint64_t>(i));
  }
  std::FILE* fp = std::fopen(path.c_str(), "wb");
  CHECK(fp != nullptr);
  const size_t written = std::fwrite(data.data(), 1U, data.size(), fp);
  CHECK(written == data.size());
  const int rc = std::fclose(fp);
  CHECK(rc == 0);
}

void verify_pattern(const std::vector<uint8_t>& buf, uint64_t file_offset) {
  for (size_t i = 0; i < buf.size(); ++i) {
    const uint8_t expected = pattern_byte(file_offset + static_cast<uint64_t>(i));
    CHECK(buf[i] == expected);
  }
}

int count_open_fds() {
  DIR* dir = ::opendir("/proc/self/fd");
  if (dir == nullptr) {
    return -1;
  }
  int count = 0;
  while (struct dirent* ent = ::readdir(dir)) {
    if (ent->d_name[0] != '.') {
      ++count;
    }
  }
  ::closedir(dir);
  return count;
}

std::string make_temp_path(const char* tag) {
  const long pid = static_cast<long>(::getpid());
  return "/tmp/strata_test_io_uring_" + std::string(tag) + "_" + std::to_string(pid) + ".gguf";
}

// Test 1: 4 KiB-aligned multi-request batch simulating NemoChonk-Nano-95B & Qwen4 GGUF shards.
IoBackend test_aligned_batch(const std::string& path) {
  IoUringDirectLoader loader;
  std::string err;
  const bool opened = loader.open(path, &err);
  CHECK(opened);
  CHECK(loader.is_open());
  CHECK(loader.file_size() == 256U * 1024U);
  CHECK(loader.backend() == IoBackend::kIoUring ||
         loader.backend() == IoBackend::kPreadFallback);

  std::vector<uint8_t> shard0(4U * 1024U, 0U);
  std::vector<uint8_t> shard1(16U * 1024U, 0U);
  std::vector<uint8_t> shard2(64U * 1024U, 0U);
  std::vector<uint8_t> shard3(8U * 1024U, 0U);

  const std::vector<ReadRequest> reqs = {
      ReadRequest{0ULL, shard0.data(), shard0.size()},
      ReadRequest{16U * 1024ULL, shard1.data(), shard1.size()},
      ReadRequest{64U * 1024ULL, shard2.data(), shard2.size()},
      ReadRequest{248U * 1024ULL, shard3.data(), shard3.size()},
  };

  const bool ok = loader.submit_read_batch(reqs, &err);
  CHECK(ok);

  verify_pattern(shard0, 0ULL);
  verify_pattern(shard1, 16U * 1024ULL);
  verify_pattern(shard2, 64U * 1024ULL);
  verify_pattern(shard3, 248U * 1024ULL);

  const IoUringStats& st = loader.stats();
  const uint64_t expected_bytes =
      shard0.size() + shard1.size() + shard2.size() + shard3.size();
  CHECK(st.bytes_read == expected_bytes);
  CHECK(st.batches_submitted == 1U);
  if (!st.o_direct_active) {
    CHECK(st.page_cache_dropped_bytes >= expected_bytes);
  }

  std::printf("  [PASS] test_aligned_batch (backend=%s, o_direct=%s, reg_bufs=%u, bytes=%llu)\n",
              io_backend_name(st.backend_used), st.o_direct_active ? "true" : "false",
              st.registered_buffers, static_cast<unsigned long long>(st.bytes_read));
  return st.backend_used;
}

// Test 2: Unaligned offsets & arbitrary lengths including cross-page and exact-EOF slices.
void test_unaligned_batch(const std::string& path) {
  IoUringDirectLoader loader;
  std::string err;
  CHECK(loader.open(path, &err));

  std::vector<uint8_t> s0(1U, 0U);
  std::vector<uint8_t> s1(37U, 0U);
  std::vector<uint8_t> s2(4097U, 0U);
  std::vector<uint8_t> s3(8193U, 0U);
  std::vector<uint8_t> s4(19U, 0U);

  const uint64_t eof_off = 256U * 1024ULL - s4.size();
  const std::vector<ReadRequest> reqs = {
      ReadRequest{13ULL, s0.data(), s0.size()},
      ReadRequest{4095ULL, s1.data(), s1.size()},
      ReadRequest{4097ULL, s2.data(), s2.size()},
      ReadRequest{131071ULL, s3.data(), s3.size()},
      ReadRequest{eof_off, s4.data(), s4.size()},
      ReadRequest{1024ULL, nullptr, 0U},  // zero-length no-op must succeed
  };

  CHECK(loader.submit_read_batch(reqs, &err));

  verify_pattern(s0, 13ULL);
  verify_pattern(s1, 4095ULL);
  verify_pattern(s2, 4097ULL);
  verify_pattern(s3, 131071ULL);
  verify_pattern(s4, eof_off);

  const uint64_t expected_bytes = s0.size() + s1.size() + s2.size() + s3.size() + s4.size();
  CHECK(loader.stats().bytes_read == expected_bytes);
  CHECK(loader.stats().batches_submitted == 1U);

  std::printf("  [PASS] test_unaligned_batch (bytes=%llu)\n",
              static_cast<unsigned long long>(loader.stats().bytes_read));
}

// Test 3: Multi-wave ring wrap-around and oversized tensor shard chunking (> staging buffer size).
void test_multi_wave_and_oversized_shard(const std::string& path) {
  IoUringConfig cfg;
  cfg.queue_depth = 4U;
  cfg.staging_buffer_count = 4U;
  cfg.staging_buffer_bytes = 16U * 1024U;  // 16 KiB staging slots

  IoUringDirectLoader loader(cfg);
  std::string err;
  CHECK(loader.open(path, &err));

  // Single 150 KiB unaligned shard (forces ~10 chunks across 4 staging buffers & 3+ waves)
  // plus 6 smaller shards in the same batch.
  std::vector<uint8_t> big_shard(150U * 1024U + 333U, 0U);
  std::vector<std::vector<uint8_t>> small_shards(6U);
  std::vector<ReadRequest> reqs;
  reqs.push_back(ReadRequest{777ULL, big_shard.data(), big_shard.size()});
  for (size_t i = 0; i < small_shards.size(); ++i) {
    small_shards[i].assign(5000U + i * 111U, 0U);
    const uint64_t off = 180U * 1024ULL + static_cast<uint64_t>(i) * 9000ULL + 17ULL;
    reqs.push_back(ReadRequest{off, small_shards[i].data(), small_shards[i].size()});
  }

  CHECK(loader.submit_read_batch(reqs, &err));
  verify_pattern(big_shard, 777ULL);

  uint64_t expected_bytes = big_shard.size();
  for (size_t i = 0; i < small_shards.size(); ++i) {
    const uint64_t off = 180U * 1024ULL + static_cast<uint64_t>(i) * 9000ULL + 17ULL;
    verify_pattern(small_shards[i], off);
    expected_bytes += small_shards[i].size();
  }

  CHECK(loader.stats().bytes_read == expected_bytes);
  CHECK(loader.stats().batches_submitted == 1U);

  std::printf("  [PASS] test_multi_wave_and_oversized_shard (bytes=%llu)\n",
              static_cast<unsigned long long>(loader.stats().bytes_read));
}

// Test 4: Explicit pread_fallback verification (guarantees fallback path parity).
void test_pread_fallback_parity(const std::string& path) {
  IoUringConfig cfg;
  cfg.force_pread_fallback = true;
  cfg.staging_buffer_bytes = 32U * 1024U;

  IoUringDirectLoader loader(cfg);
  std::string err;
  CHECK(loader.open(path, &err));
  CHECK(loader.backend() == IoBackend::kPreadFallback);
  CHECK(loader.stats().registered_buffers == 0U);

  std::vector<uint8_t> a(12345U, 0U);
  std::vector<uint8_t> b(45678U, 0U);
  const std::vector<ReadRequest> reqs = {
      ReadRequest{555ULL, a.data(), a.size()},
      ReadRequest{100000ULL, b.data(), b.size()},
  };

  CHECK(loader.submit_read_batch(reqs, &err));
  verify_pattern(a, 555ULL);
  verify_pattern(b, 100000ULL);
  CHECK(loader.stats().bytes_read == a.size() + b.size());
  CHECK(loader.stats().batches_submitted == 1U);

  std::printf("  [PASS] test_pread_fallback_parity (bytes=%llu, dropped_cache=%llu)\n",
              static_cast<unsigned long long>(loader.stats().bytes_read),
              static_cast<unsigned long long>(loader.stats().page_cache_dropped_bytes));
}

// Test 5: Unaligned-size file EOF read (non-4KiB-multiple file size).
void test_unaligned_file_eof() {
  const std::string path = make_temp_path("short_eof");
  ScopedTempFile tmp(path);
  constexpr size_t kOddFileSize = 10000U;  // 2 * 4096 + 1808
  write_pattern_file(path, kOddFileSize);

  IoUringDirectLoader loader;
  std::string err;
  CHECK(loader.open(path, &err));
  CHECK(loader.file_size() == kOddFileSize);

  std::vector<uint8_t> tail(2500U, 0U);
  const uint64_t off = kOddFileSize - tail.size();
  const std::vector<ReadRequest> reqs = {
      ReadRequest{off, tail.data(), tail.size()},
  };
  CHECK(loader.submit_read_batch(reqs, &err));
  verify_pattern(tail, off);
  CHECK(loader.stats().bytes_read == tail.size());

  std::printf("  [PASS] test_unaligned_file_eof (file_size=%zu)\n", kOddFileSize);
}

// Test 6: Error handling for invalid paths, directories, out-of-bounds, null dst, closed loader.
void test_error_handling(const std::string& valid_path) {
  IoUringDirectLoader loader;
  std::string err;

  // Closed loader read must fail.
  uint8_t dummy = 0U;
  CHECK(!loader.submit_read_batch({ReadRequest{0ULL, &dummy, 1U}}, &err));
  CHECK(!err.empty());

  // Empty path must fail.
  err.clear();
  CHECK(!loader.open("", &err));
  CHECK(!err.empty());
  CHECK(!loader.is_open());

  // Non-existent path must fail.
  err.clear();
  CHECK(!loader.open("/tmp/strata_nonexistent_gguf_file_does_not_exist_99999.gguf", &err));
  CHECK(!err.empty());
  CHECK(!loader.is_open());

  // Directory path must fail.
  err.clear();
  CHECK(!loader.open("/tmp", &err));
  CHECK(!err.empty());
  CHECK(!loader.is_open());

  // Valid file: test out-of-bounds and null dst.
  CHECK(loader.open(valid_path, &err));
  err.clear();
  CHECK(!loader.submit_read_batch({ReadRequest{0ULL, nullptr, 16U}}, &err));
  CHECK(!err.empty());

  err.clear();
  CHECK(!loader.submit_read_batch({ReadRequest{256U * 1024ULL, &dummy, 1U}}, &err));
  CHECK(!err.empty());

  err.clear();
  CHECK(!loader.submit_read_batch({ReadRequest{256U * 1024ULL - 4U, &dummy, 8U}}, &err));
  CHECK(!err.empty());

  // Empty batch succeeds cleanly.
  CHECK(loader.submit_read_batch({}, &err));

  // P1: uint64_t offset + length wraparound overflow must be rejected cleanly.
  err.clear();
  CHECK(!loader.submit_read_batch(
      {ReadRequest{std::numeric_limits<uint64_t>::max() - 16ULL, &dummy, 32U}}, &err));
  CHECK(!err.empty());

  // P1: 0-byte empty file: opens cleanly, empty/zero-len read succeeds, 1-byte read rejected.
  {
    const std::string empty_path = make_temp_path("empty_0b");
    ScopedTempFile empty_tmp(empty_path);
    write_pattern_file(empty_path, 0U);
    IoUringDirectLoader empty_loader;
    err.clear();
    CHECK(empty_loader.open(empty_path, &err));
    CHECK(empty_loader.file_size() == 0ULL);
    CHECK(empty_loader.submit_read_batch({ReadRequest{0ULL, nullptr, 0U}}, &err));
    err.clear();
    CHECK(!empty_loader.submit_read_batch({ReadRequest{0ULL, &dummy, 1U}}, &err));
    CHECK(!err.empty());
  }

  // P1: Invalid/zero/unaligned IoUringConfig must be safely sanitized without UB/crash.
  {
    IoUringConfig bad_cfg;
    bad_cfg.queue_depth = 0U;
    bad_cfg.staging_buffer_count = 0U;
    bad_cfg.staging_buffer_bytes = 1000U;  // non-4KiB-aligned
    IoUringDirectLoader san_loader(bad_cfg);
    err.clear();
    CHECK(san_loader.open(valid_path, &err));
    std::vector<uint8_t> small(64U, 0U);
    CHECK(san_loader.submit_read_batch({ReadRequest{128ULL, small.data(), small.size()}}, &err));
    verify_pattern(small, 128ULL);
  }

  std::printf("  [PASS] test_error_handling\n");
}

// Test 7: Clean RAII teardown, move semantics, and zero file descriptor leaks.
void test_raii_and_zero_fd_leaks(const std::string& path) {
  const int fds_before = count_open_fds();

  for (int iter = 0; iter < 8; ++iter) {
    IoUringDirectLoader a;
    std::string err;
    CHECK(a.open(path, &err));

    IoUringDirectLoader b(std::move(a));
    CHECK(!a.is_open());
    CHECK(b.is_open());

    IoUringDirectLoader c;
    c = std::move(b);
    CHECK(!b.is_open());
    CHECK(c.is_open());

    std::vector<uint8_t> buf(4096U, 0U);
    CHECK(c.submit_read_batch({ReadRequest{4096ULL, buf.data(), buf.size()}}, &err));
    verify_pattern(buf, 4096ULL);
  }

  const int fds_after = count_open_fds();
  if (fds_before >= 0 && fds_after >= 0) {
    CHECK(fds_after == fds_before);
  }

  std::printf("  [PASS] test_raii_and_zero_fd_leaks (fds_before=%d, fds_after=%d)\n",
              fds_before, fds_after);
}

}  // namespace

int main() {
  const std::string path = make_temp_path("main_256k");
  ScopedTempFile tmp(path);
  write_pattern_file(path, 256U * 1024U);

  std::printf("Running IoUringDirectLoader tests...\n");
  const IoBackend detected = test_aligned_batch(path);
  test_unaligned_batch(path);
  test_multi_wave_and_oversized_shard(path);
  test_pread_fallback_parity(path);
  test_unaligned_file_eof();
  test_error_handling(path);
  test_raii_and_zero_fd_leaks(path);

  std::printf("ALL 7 TESTS PASSED (detected backend: %s)\n", io_backend_name(detected));
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}
