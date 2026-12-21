// engine/src/platform/direct_file_rw.hpp - Linux O_DIRECT + io_uring read-write DirectFile layer.
//
// Ported from jesdga95/basalt PR #2705 without modifying engine/include/strata/platform/direct_file.hpp.
// Reuses strata::platform::ReadReq and strata::platform::Completion directly.
#pragma once

#include "strata/platform/direct_file.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::platform {

class DirectFileRw {
public:
    using ReadRequest = strata::platform::ReadReq;
    using Completion = strata::platform::Completion;
    static constexpr uint32_t alignment() noexcept { return 4096u; }
    static constexpr uint64_t WAKE_TAG = ~0ull;

    DirectFileRw();
    ~DirectFileRw();
    DirectFileRw(const DirectFileRw&) = delete;
    DirectFileRw& operator=(const DirectFileRw&) = delete;

    /// Creates or truncates a read-write file at `path`.
    /// Opens with O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC | O_DIRECT on Linux, falling back to
    /// buffered I/O (is_direct() == false) when the filesystem rejects O_DIRECT with EINVAL (e.g. tmpfs).
    bool create_rw(const std::string& path, std::string& err, int workers = 0);

    /// Creates a unique, anonymous scratch file inside `dir` with filename starting with `prefix`.
    /// Opens with O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC | O_DIRECT (falling back to buffered I/O on EINVAL)
    /// and immediately calls unlink() so crashed/killed processes leave zero scratch files behind.
    bool create_rw_exclusive(const std::string& dir, const std::string& prefix, std::string& err, int workers = 0);
    /// Overload creating an exclusive anonymous scratch file at an exact path (unlinked immediately on open).
    bool create_rw_exclusive(const std::string& path, std::string& err, int workers = 0);

    /// Synchronously writes `bytes` from `buf` at `offset`, handling EINTR and short writes.
    /// Enforces 4096-byte alignment (offset, buf, bytes) when O_DIRECT is active.
    bool write_all(uint64_t offset, const void* buf, size_t bytes, std::string& err);

    /// Synchronously reads up to `bytes` into `buf` at `offset`, handling EINTR and EOF short reads cleanly.
    /// Stores the actual number of bytes transferred in `*bytes_read` when non-null.
    /// Enforces 4096-byte alignment (offset, buf, bytes) when O_DIRECT is active.
    bool read_all(uint64_t offset, void* buf, size_t bytes, size_t* bytes_read, std::string& err);
    /// Strict full-read overload: fails if fewer than `bytes` are read (e.g. truncated EOF).
    bool read_all(uint64_t offset, void* buf, size_t bytes, std::string& err) {
        size_t got = 0;
        if (!read_all(offset, buf, bytes, &got, err)) return false;
        if (got != bytes) {
            err = "direct_file_rw: short read (" + std::to_string(got) + " / " + std::to_string(bytes) + " bytes)";
            return false;
        }
        return true;
    }

    /// Resizes the open file via ftruncate().
    bool truncate(uint64_t bytes, std::string& err);

    /// Queues up to `count` async reads. Uses raw Linux io_uring syscalls (512-entry SQ/CQ) when
    /// available, with automatic fallback to a POSIX pread thread pool. Returns the number queued (0..count).
    /// Every queued request produces exactly one Completion.
    bool submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
        ReadReq req{offset, buffer, length, tag};
        return submit_batch(&req, 1, err) == 1;
    }
    int submit_batch(const ReadReq* reqs, int count, std::string& err);

    /// Waits for up to `max` completions; returns how many were written to `out`.
    /// `timeout_ms` < 0 waits forever; 0 polls. `wake()` produces one Completion with tag `WAKE_TAG`.
    int wait(Completion* out, int max, int timeout_ms);

    /// Wakes a thread blocked in `wait()` (thread-safe).
    void wake();

    /// Closes the file, drains any in-flight io_uring requests, and stops fallback worker threads.
    void close();

    bool is_open() const;
    bool is_direct() const;
    bool bypasses_cache() const { return is_direct(); }
    uint64_t size() const;

    /// Allocation helpers for 4096-byte aligned I/O buffers.
    static void* alloc_aligned(size_t bytes);
    static void free_aligned(void* p);

private:
    bool finish_open(const std::string& label, std::string& err, int workers);

    struct Impl;
    Impl* impl_ = nullptr;
};

}  // namespace strata::platform
