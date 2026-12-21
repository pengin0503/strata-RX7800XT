// tests/test_kv_disk_verifier_abort_s11p31.cpp
// Host-side C++20 fail-closed test for KvDiskBacking storage error propagation (Track 7, s11p31).
// Ported from PR #2705 tests/models/qwen4exp/kv_disk_verifier_test.cpp.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iengine/include -Iengine/src
//       tests/test_kv_disk_verifier_abort_s11p31.cpp engine/src/core/kv_disk_backing.cpp
//       engine/src/platform/direct_file_rw_posix.cpp -o test_kv_disk_verifier_abort_s11p31

#include "core/kv_disk_backing.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
namespace k = strata::kernels;

namespace {

int g_failures = 0;

void check(bool ok, const char* label) {
    std::printf("kv_disk_verifier_abort %-50s -> %s\n", label, ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

struct TempDirGuard {
    fs::path path;
    explicit TempDirGuard(const std::string& name) : path(fs::temp_directory_path() / name) {
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Mirrors Verifier's error-priority rule: storage error takes precedence over generic timeout.
std::string classify_verify_failure(const k::KvDiskBacking& backing, bool generic_timeout) {
    if (backing.has_error()) {
        return "verify: kv_disk failed (" + backing.last_error() + "); the window is discarded";
    }
    if (generic_timeout) {
        return "verify: generic timeout";
    }
    return {};
}

}  // namespace

int main() {
    TempDirGuard tmp("strata_kv_disk_abort_s11p31_" + std::to_string(static_cast<long long>(::getpid())));

    k::KvDiskBacking disk;
    std::string err;
    check(disk.init(tmp.path.string(), /*n_layers=*/1, /*max_blocks=*/256, /*ring_blocks=*/64, err),
          "KvDiskBacking::init succeeds");

    std::vector<int8_t> ring_k(64 * static_cast<size_t>(k::kKvDiskHalfCodeBytes), 7);
    std::vector<int8_t> ring_v(64 * static_cast<size_t>(k::kKvDiskHalfCodeBytes), -5);
    check(disk.register_layer(0, ring_k.data(), ring_v.data(), err), "register_layer(0) succeeds");

    // Flush 16 blocks to disk, then truncate backing file to 0 bytes to inject a short-read storage fault.
    check(disk.flush_committed(0, 16, 1, err) && disk.flushed_blocks(0) == 16, "flush_committed writes 16 blocks");
    check(disk.truncate_backing_for_test(0), "truncate_backing_for_test(0) shrinks unlinked file");

    // Ring doorbell requesting block 4 -> worker encounters 0-byte short read -> latches error fail-closed.
    auto* db = disk.doorbell();
    disk.disk_blocks_buf()[0] = 4;
    db->layer = 0;
    db->miss_count = 1;
    db->ring_count = 0;
    const uint64_t req = db->req_seq + 1;
    std::atomic_thread_fence(std::memory_order_release);
    db->req_seq = req;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (db->done_seq < req && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    check(db->done_seq == req, "worker completes failed doorbell without hanging");
    check(disk.has_error(), "KvDiskBacking::has_error() latched on short read");
    check(db->failed == 1u, "doorbell.failed == 1 on short read");
    check(db->wait_abort == 1u, "doorbell.wait_abort == 1 on short read");
    check(!disk.last_error().empty(), "last_error() records diagnostic message");

    const std::string msg = classify_verify_failure(disk, /*generic_timeout=*/true);
    check(msg.find("kv_disk failed") != std::string::npos,
          "verifier prioritizes kv_disk storage error over generic timeout");

    // Release must stop worker and free resources cleanly without hanging.
    const auto t0 = std::chrono::steady_clock::now();
    disk.release();
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    check(dt_ms < 2000, "release() completes cleanly without hanging");

    std::printf("test_kv_disk_verifier_abort_s11p31: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
