// tests/test_direct_file_rw_s11p31.cpp
// Host-side C++20 unit test for strata::platform::DirectFileRw (Track 1, s11p31).
// Ported from PR #2705 tests/platform/direct_file_rw_test.cpp.
//
// Build:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -pthread -Iengine/include -Iengine/src
//       tests/test_direct_file_rw_s11p31.cpp engine/src/platform/direct_file_rw_posix.cpp
//       -o test_direct_file_rw_s11p31

#include "platform/direct_file_rw.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

void check(bool ok, const char* label) {
    std::printf("direct_file_rw %-56s -> %s\n", label, ok ? "ok" : "FAIL");
    if (!ok) ++g_failures;
}

void fill_page(uint8_t* p, uint32_t page, uint64_t seed) {
    for (uint32_t i = 0; i < page; i += 4) {
        const uint32_t v = static_cast<uint32_t>(seed * 2654435761ull + i);
        std::memcpy(p + i, &v, sizeof(v));
    }
}

bool verify_page(const uint8_t* p, uint32_t page, uint64_t seed) {
    for (uint32_t i = 0; i < page; i += 4) {
        const uint32_t want = static_cast<uint32_t>(seed * 2654435761ull + i);
        uint32_t got = 0;
        std::memcpy(&got, p + i, sizeof(got));
        if (got != want) return false;
    }
    return true;
}

size_t count_files_in_dir(const fs::path& dir) {
    size_t count = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (entry.is_regular_file(ec)) ++count;
    }
    return count;
}

struct AlignedBuf {
    uint8_t* ptr = nullptr;
    explicit AlignedBuf(size_t bytes)
        : ptr(static_cast<uint8_t*>(strata::platform::DirectFileRw::alloc_aligned(bytes))) {}
    ~AlignedBuf() { strata::platform::DirectFileRw::free_aligned(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
};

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

}  // namespace

int main() {
    using strata::platform::DirectFileRw;
    using Completion = DirectFileRw::Completion;
    using ReadRequest = DirectFileRw::ReadRequest;

    const uint32_t page = DirectFileRw::alignment();
    check(page == 4096u, "alignment() is 4096 bytes");

    TempDirGuard tmp("strata_direct_file_rw_s11p31_" + std::to_string(static_cast<long long>(::getpid())));
    const std::string excl_path = (tmp.path / "kv_backing_excl.bin").string();

    constexpr size_t kLowPages = 16;
    constexpr size_t kHighPages = 8;
    constexpr uint64_t kHighBasePage = 16384;  // 64 MiB sparse offset
    const size_t total_pages = kLowPages + kHighPages;

    AlignedBuf wbuf(total_pages * page);
    AlignedBuf rbuf(total_pages * page);
    check(wbuf.ptr != nullptr && rbuf.ptr != nullptr, "alloc_aligned succeeds");
    if (wbuf.ptr == nullptr || rbuf.ptr == nullptr) return 1;
    check((reinterpret_cast<uintptr_t>(wbuf.ptr) % page) == 0 &&
              (reinterpret_cast<uintptr_t>(rbuf.ptr) % page) == 0,
          "alloc_aligned returns 4096-byte aligned pointers");

    DirectFileRw f;
    std::string err;

    // 1. Closed-file rejections.
    check(!f.write_all(0, wbuf.ptr, page, err) && !err.empty(), "write_all rejected when closed");
    err.clear();
    check(!f.read_all(0, rbuf.ptr, page, err) && !err.empty(), "read_all rejected when closed");

    // 2. Exclusive create unlinks on open -> 0 visible files in temp dir.
    err.clear();
    check(f.create_rw_exclusive(excl_path, err, 4), "create_rw_exclusive opens backing file");
    check(f.is_open() && f.size() == 0, "new exclusive file starts open and empty");
    check(count_files_in_dir(tmp.path) == 0, "create_rw_exclusive leaves 0 files in temp dir");

    // 3. Contiguous aligned 4096 B write_all / read_all roundtrip.
    for (size_t i = 0; i < kLowPages; ++i) fill_page(wbuf.ptr + i * page, page, 100 + i);
    err.clear();
    check(f.write_all(0, wbuf.ptr, kLowPages * page, err), "contiguous write_all");
    check(f.size() == static_cast<uint64_t>(kLowPages) * page, "size tracks contiguous write");

    std::memset(rbuf.ptr, 0, kLowPages * page);
    err.clear();
    check(f.read_all(0, rbuf.ptr, kLowPages * page, err), "contiguous read_all");
    bool low_ok = true;
    for (size_t i = 0; i < kLowPages; ++i) low_ok &= verify_page(rbuf.ptr + i * page, page, 100 + i);
    check(low_ok, "contiguous read_all roundtrip bit-exact");

    // 4. Sparse high-offset write_all / read_all roundtrip.
    const uint64_t high_off = kHighBasePage * page;
    for (size_t i = 0; i < kHighPages; ++i) fill_page(wbuf.ptr + (kLowPages + i) * page, page, 1000 + i);
    err.clear();
    check(f.write_all(high_off, wbuf.ptr + kLowPages * page, kHighPages * page, err), "sparse high-offset write_all");
    check(f.size() == high_off + static_cast<uint64_t>(kHighPages) * page, "size tracks sparse high-offset write");

    std::memset(rbuf.ptr, 0, total_pages * page);
    err.clear();
    check(f.read_all(high_off, rbuf.ptr + kLowPages * page, kHighPages * page, err), "sparse high-offset read_all");
    bool high_ok = true;
    for (size_t i = 0; i < kHighPages; ++i) high_ok &= verify_page(rbuf.ptr + (kLowPages + i) * page, page, 1000 + i);
    check(high_ok, "sparse high-offset read_all roundtrip bit-exact");

    // 5. Async submit_batch / wait across low + high offsets.
    Completion extra{};
    check(f.wait(&extra, 1, 0) == 0, "no spurious completion after sync I/O");

    std::memset(rbuf.ptr, 0, total_pages * page);
    std::vector<ReadRequest> reqs(total_pages);
    for (size_t i = 0; i < total_pages; ++i) {
        reqs[i].offset = (i < kLowPages) ? static_cast<uint64_t>(i) * page
                                         : high_off + static_cast<uint64_t>(i - kLowPages) * page;
        reqs[i].buffer = rbuf.ptr + i * page;
        reqs[i].length = page;
        reqs[i].tag = static_cast<uint64_t>(i);
    }
    err.clear();
    const int submitted = f.submit_batch(reqs.data(), static_cast<int>(reqs.size()), err);
    check(submitted == static_cast<int>(reqs.size()), "submit_batch accepts all low+high read requests");

    std::vector<bool> seen(total_pages, false);
    int got = 0;
    bool async_ok = (submitted == static_cast<int>(reqs.size()));
    while (got < submitted) {
        Completion batch[8];
        const int n = f.wait(batch, 8, 5000);
        if (n <= 0) { async_ok = false; break; }
        for (int j = 0; j < n; ++j) {
            const Completion& c = batch[j];
            if (c.tag >= total_pages || seen[c.tag] || !c.ok || c.bytes != page) {
                async_ok = false;
                continue;
            }
            seen[c.tag] = true;
            ++got;
        }
    }
    for (size_t i = 0; i < total_pages; ++i) {
        const uint64_t seed = (i < kLowPages) ? (100 + i) : (1000 + (i - kLowPages));
        async_ok &= seen[i] && verify_page(rbuf.ptr + i * page, page, seed);
    }
    check(async_ok, "async submit_batch/wait reads match bit-exact");

    // 6. wake() interrupts a blocking wait() with WAKE_TAG.
    std::atomic<bool> saw_wake{false};
    std::thread waiter([&]() {
        Completion c{};
        const int n = f.wait(&c, 1, 5000);
        if (n == 1 && c.tag == DirectFileRw::WAKE_TAG) {
            saw_wake.store(true, std::memory_order_release);
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    f.wake();
    waiter.join();
    check(saw_wake.load(std::memory_order_acquire), "wake() delivers WAKE_TAG completion");

    // 7. Truncate open exclusive handle + EOF / short-read behavior.
    err.clear();
    check(f.truncate(page, err) && f.size() == page, "truncate shrinks open exclusive file to 1 page");
    err.clear();
    check(!f.read_all(page, rbuf.ptr, page, err), "sync read_all past truncated EOF fails");
    err.clear();
    check(!f.read_all(0, rbuf.ptr, 2ull * page, err), "sync read_all crossing truncated EOF fails (short read)");

    ReadRequest eof_req{};
    eof_req.offset = page;
    eof_req.buffer = rbuf.ptr;
    eof_req.length = page;
    eof_req.tag = 999;
    err.clear();
    check(f.submit_batch(&eof_req, 1, err) == 1, "async submit_batch past truncated EOF queues");
    Completion eof_c{};
    check(f.wait(&eof_c, 1, 5000) == 1 && eof_c.tag == 999 && eof_c.bytes == 0,
          "async read past truncated EOF returns 0-byte completion");

    // 8. Close leaves 0 files behind.
    f.close();
    check(!f.is_open(), "close() clears is_open()");
    check(count_files_in_dir(tmp.path) == 0, "temp dir remains empty after close()");

    std::printf("test_direct_file_rw_s11p31: %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
