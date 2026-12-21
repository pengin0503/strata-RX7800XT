// tests/test_kv_disk_backing_parity_s11p31.cpp
// Host-side C++20 unit/parity test for KvDiskBacking, KvDiskRegistry, and ring/miss helpers (Tracks 2 & 3, s11p31).
// Ported from PR #2705 tests/models/qwen4exp/kernels/kv_stream_disk_parity.cpp.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iengine/include -Iengine/src
//       tests/test_kv_disk_backing_parity_s11p31.cpp engine/src/core/kv_disk_backing.cpp
//       engine/src/platform/direct_file_rw_posix.cpp -o test_kv_disk_backing_parity_s11p31

#include "core/kv_disk_backing.hpp"
#include "kernels/hip/kv_stream_disk_gfx1101.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
namespace k = strata::kernels;

namespace {

int g_failures = 0;

void check(bool ok, const char* label) {
    std::printf("kv_disk_backing_parity %-50s -> %s\n", label, ok ? "ok" : "FAIL");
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

struct HostRing {
    int64_t ring_blocks = 0;
    static constexpr size_t kHalfBytes = static_cast<size_t>(k::kKvDiskHalfCodeBytes);
    std::vector<int8_t> k_q;
    std::vector<int8_t> v_q;

    explicit HostRing(int64_t blocks)
        : ring_blocks(blocks),
          k_q(static_cast<size_t>(blocks) * kHalfBytes, 0),
          v_q(static_cast<size_t>(blocks) * kHalfBytes, 0) {}

    void write_block(int64_t block_id, int layer_tag) {
        const int64_t slot = k::kv_disk_wrap_block(block_id, ring_blocks);
        const size_t coff = static_cast<size_t>(slot) * kHalfBytes;
        for (size_t i = 0; i < kHalfBytes; ++i) {
            k_q[coff + i] = static_cast<int8_t>(((block_id * 7 + layer_tag * 13 + static_cast<int64_t>(i)) % 120) - 60);
            v_q[coff + i] = static_cast<int8_t>(((block_id * 11 + layer_tag * 17 + static_cast<int64_t>(i) * 3) % 120) - 60);
        }
    }
};

struct StagePool {
    int64_t n_blocks = 0;
    static constexpr size_t kHalfBytes = static_cast<size_t>(k::kKvDiskHalfCodeBytes);
    std::vector<int8_t> k_q;
    std::vector<int8_t> v_q;

    explicit StagePool(int64_t blocks)
        : n_blocks(blocks),
          k_q(static_cast<size_t>(blocks) * kHalfBytes, 0),
          v_q(static_cast<size_t>(blocks) * kHalfBytes, 0) {}

    void fill_deterministic(int layer_tag) {
        for (int64_t b = 0; b < n_blocks; ++b) {
            const size_t coff = static_cast<size_t>(b) * kHalfBytes;
            for (size_t i = 0; i < kHalfBytes; ++i) {
                k_q[coff + i] = static_cast<int8_t>(((b * 7 + layer_tag * 13 + static_cast<int64_t>(i)) % 120) - 60);
                v_q[coff + i] = static_cast<int8_t>(((b * 11 + layer_tag * 17 + static_cast<int64_t>(i) * 3) % 120) - 60);
            }
        }
    }
};

}  // namespace

int main() {
    TempDirGuard tmp("strata_kv_disk_parity_s11p31_" + std::to_string(static_cast<long long>(::getpid())));

    constexpr int kLayers = 2;
    constexpr int64_t kMaxBlocks = 1024;
    constexpr int64_t kRingBlocks = 512;
    constexpr int64_t kPageSize = 4;

    // 1. Track 3 ring wrap helpers.
    check(k::kv_disk_wrap_block(0, kRingBlocks) == 0, "kv_disk_wrap_block(0, 512) == 0");
    check(k::kv_disk_wrap_block(511, kRingBlocks) == 511, "kv_disk_wrap_block(511, 512) == 511");
    check(k::kv_disk_wrap_block(512, kRingBlocks) == 0, "kv_disk_wrap_block(512, 512) wraps to 0");
    check(k::kv_disk_wrap_block(700, kRingBlocks) == 188, "kv_disk_wrap_block(700, 512) == 188");
    check(k::kv_disk_ring_block(2048, kPageSize, kRingBlocks) == 0, "kv_disk_ring_block(2048, 4, 512) == 0");

    // 2. Init + register_layer + KvDiskRegistry attach/find/detach.
    auto disk = std::make_shared<k::KvDiskBacking>();
    std::string err;
    check(disk->init(tmp.path.string(), kLayers, kMaxBlocks, kRingBlocks, err), "KvDiskBacking::init succeeds");

    int dummy_session = 0;
    int dummy_layer0 = 0;
    auto& reg = k::KvDiskRegistry::instance();
    reg.attach_session(&dummy_session, disk);
    reg.attach_layer(&dummy_layer0, disk.get(), 0, kRingBlocks);
    check(reg.active_count() >= 2, "KvDiskRegistry active_count tracks bindings");
    check(reg.find_session(&dummy_session) == disk, "KvDiskRegistry::find_session matches");
    check(reg.find_layer(&dummy_layer0).valid() && reg.find_layer(&dummy_layer0).layer_id == 0,
          "KvDiskRegistry::find_layer matches");

    HostRing ring0(kRingBlocks);
    HostRing ring1(kRingBlocks);
    check(disk->register_layer(0, ring0.k_q.data(), ring0.v_q.data(), err), "register_layer(0) succeeds");
    check(disk->register_layer(1, ring1.k_q.data(), ring1.v_q.data(), err), "register_layer(1) succeeds");

    // 3. Ring wrap past 512 blocks with flush_all_layers(min_batch=64) and flush_committed.
    constexpr int64_t kTotalBlocks = 640;
    for (int64_t b = 0; b < kTotalBlocks; ++b) {
        ring0.write_block(b, 0);
        ring1.write_block(b, 1);
        const int64_t pending = (b + 1) - disk->flushed_blocks(0);
        if (pending == 32 && b == 31) {
            const int64_t before = disk->flushed_blocks(0);
            check(disk->flush_all_layers(b + 1, /*min_batch=*/64, err), "flush_all_layers below min_batch=64 succeeds");
            check(disk->flushed_blocks(0) == before && disk->flushed_blocks(1) == before,
                  "flush_all_layers defers below min_batch=64");
        } else if (pending == 64) {
            check(disk->flush_all_layers(b + 1, /*min_batch=*/64, err), "flush_all_layers at min_batch=64 succeeds");
        }
    }
    check(disk->flush_committed(0, kTotalBlocks, 1, err) && disk->flushed_blocks(0) == kTotalBlocks,
          "flush_committed finishes layer 0 past ring wrap");
    check(disk->flush_committed(1, kTotalBlocks, 1, err) && disk->flushed_blocks(1) == kTotalBlocks,
          "flush_committed finishes layer 1 past ring wrap");

    // 4. flush_from_stage / stage_to_device bit-exact roundtrip.
    constexpr int64_t kStageBlocks = 128;
    StagePool src0(kStageBlocks);
    StagePool dst0(kStageBlocks);
    src0.fill_deterministic(10);
    err.clear();
    check(disk->flush_from_stage(0, 0, kStageBlocks, src0.k_q.data(), src0.v_q.data(), err),
          "flush_from_stage writes 128 blocks");
    err.clear();
    check(disk->stage_to_device(0, 0, kStageBlocks, dst0.k_q.data(), dst0.v_q.data(), err),
          "stage_to_device reloads 128 blocks");
    check(std::memcmp(src0.k_q.data(), dst0.k_q.data(), src0.k_q.size()) == 0 &&
              std::memcmp(src0.v_q.data(), dst0.v_q.data(), src0.v_q.size()) == 0,
          "flush_from_stage -> stage_to_device roundtrip bit-exact");

    // 5. copy_tail_block_to_ring + prepare_decode_pos rewind & partial block reload.
    const int64_t tail_block = 42;
    check(disk->copy_tail_block_to_ring(0, tail_block,
                                        src0.k_q.data() + tail_block * StagePool::kHalfBytes,
                                        src0.v_q.data() + tail_block * StagePool::kHalfBytes),
          "copy_tail_block_to_ring succeeds");
    // Corrupt ring slot 42, then rewind to pos = 42 * 4 + 2 (partial block) so prepare_decode_pos reloads it from disk.
    std::memset(ring0.k_q.data() + tail_block * HostRing::kHalfBytes, 0x5A, HostRing::kHalfBytes);
    bool rewound = false;
    err.clear();
    check(disk->prepare_decode_pos(tail_block * kPageSize + 2, kPageSize, rewound, err) && rewound,
          "prepare_decode_pos rewinds and reloads partial block");
    check(std::memcmp(ring0.k_q.data() + tail_block * HostRing::kHalfBytes,
                      src0.k_q.data() + tail_block * StagePool::kHalfBytes, HostRing::kHalfBytes) == 0,
          "reloaded partial tail block matches disk bit-exact");

    // 6. Doorbell async disk read batch parity via host worker thread.
    auto* db = disk->doorbell();
    int32_t* dblocks = disk->disk_blocks_buf();
    dblocks[0] = 5;
    dblocks[1] = 17;
    dblocks[2] = 41;
    db->layer = 0;
    db->miss_count = 3;
    db->ring_count = 0;
    const uint64_t next_seq = db->req_seq + 1;
    std::atomic_thread_fence(std::memory_order_release);
    db->req_seq = next_seq;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (db->done_seq < next_seq && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(db->done_seq == next_seq && db->failed == 0, "doorbell async read batch completes cleanly");
    bool batch_ok = true;
    const int32_t want_blocks[3] = {5, 17, 41};
    for (int i = 0; i < 3; ++i) {
        const size_t off = static_cast<size_t>(i) * StagePool::kHalfBytes;
        const size_t src_off = static_cast<size_t>(want_blocks[i]) * StagePool::kHalfBytes;
        batch_ok &= (std::memcmp(disk->staging_k_buf() + off, src0.k_q.data() + src_off, StagePool::kHalfBytes) == 0);
        batch_ok &= (std::memcmp(disk->staging_v_buf() + off, src0.v_q.data() + src_off, StagePool::kHalfBytes) == 0);
    }
    check(batch_ok, "doorbell async read batch K/V staging matches bit-exact");

    // 7. Registry detach + clean release.
    reg.detach_layer(&dummy_layer0);
    reg.detach_session(&dummy_session);
    check(reg.active_count() == 0, "KvDiskRegistry returns to active_count == 0");
    disk->release();

    std::printf("test_kv_disk_backing_parity_s11p31: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
