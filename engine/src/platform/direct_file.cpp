// src/platform/direct_file.cpp - see include/strata/platform/direct_file.hpp.
#include "strata/platform/direct_file.hpp"
#include "strata/platform/aux_cpus.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__linux__) && defined(__x86_64__)
#include <xmmintrin.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/aio_abi.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#endif
#endif

namespace strata::platform {

double now_us() {
    using namespace std::chrono;
    return static_cast<double>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()) / 1000.0;
}

void* DirectFile::alloc_aligned(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(_WIN32)
    if (bytes > (std::numeric_limits<size_t>::max)() - static_cast<size_t>(alignment())) return nullptr;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#elif defined(__linux__)
    // Align large I/O slabs (>= 2 MiB) to 2 MiB and hint MADV_HUGEPAGE for Zen 5 dTLB & O_DIRECT DMA.
    constexpr size_t kHuge = 2ull << 20;
    const size_t req_align = bytes >= kHuge ? kHuge : static_cast<size_t>(alignment());
    if (bytes > (std::numeric_limits<size_t>::max)() - req_align) return nullptr;
    void* p = nullptr;
    if (posix_memalign(&p, req_align, bytes) != 0) {
        if (req_align > alignment() && posix_memalign(&p, alignment(), bytes) == 0) return p;
        return nullptr;
    }
#ifdef MADV_HUGEPAGE
    if (bytes >= kHuge) (void) ::madvise(p, bytes, MADV_HUGEPAGE);
#endif
    return p;
#else
    if (bytes > (std::numeric_limits<size_t>::max)() - static_cast<size_t>(alignment())) return nullptr;
    void* p = nullptr;
    return posix_memalign(&p, alignment(), bytes) == 0 ? p : nullptr;
#endif
}

void DirectFile::free_aligned(void* p) {
    if (p == nullptr) return;
#if defined(_WIN32)
    VirtualFree(p, 0, MEM_RELEASE);
#else
    std::free(p);
#endif
}

bool DirectFile::submit(uint64_t offset, void* buffer, uint32_t length, uint64_t tag, std::string& err) {
    const ReadReq req{offset, buffer, length, tag};
    return submit_batch(&req, 1, err) == 1;
}

namespace {
struct CoalescedSub {
    uint64_t tag = 0;
    uint32_t length = 0;
};

constexpr uint32_t kMaxCoalesceBytes = 4u << 20;  // 4 MiB cap per coalesced I/O (safe for NVMe MDTS & depth)

inline bool can_coalesce_req(const ReadReq& prev, const ReadReq& next, uint32_t run_bytes) noexcept {
    if (next.length == 0 || next.length > kMaxCoalesceBytes || run_bytes > kMaxCoalesceBytes - next.length) return false;
    if (prev.offset > (std::numeric_limits<uint64_t>::max)() - static_cast<uint64_t>(prev.length)) return false;
    if (prev.offset + static_cast<uint64_t>(prev.length) != next.offset) return false;
    const uintptr_t prev_addr = reinterpret_cast<uintptr_t>(prev.buffer);
    if (static_cast<uintptr_t>(prev.length) > (std::numeric_limits<uintptr_t>::max)() - prev_addr) return false;
    return (prev_addr + static_cast<uintptr_t>(prev.length)) == reinterpret_cast<uintptr_t>(next.buffer);
}

/// A queued read: `submit` only queues it; the pool's threads issue it (perf-review C-4 / F-2).  One thread
/// issuing every read was the limit of the n-gram table's prompt reads: ~12 us of kernel time per read, ~80K
/// reads/s, while an NVMe drive serves several times that at depth.
struct Pending {
    uint64_t offset;
    void* buffer;
    uint32_t length;
    uint64_t tag;
    std::vector<CoalescedSub> subs;  // non-empty only when >= 2 contiguous ReadReqs were coalesced
};

/// The number of issuing threads: STRATA_IO_THREADS, else 4 (Windows: overlapped submits) / 16 (POSIX fallback:
/// each thread does one blocking pread, so the thread count is the queue depth).
int io_threads(int dflt) {
    const char* v = std::getenv("STRATA_IO_THREADS");
    if (!v || !*v) return dflt;
    errno = 0;
    char* end = nullptr;
    const long long n = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE) return dflt;
    return static_cast<int>(std::clamp(n, 1LL, 64LL));
}

// Branchless power-of-2 O_DIRECT alignment check (avoids integer division on every read req).
inline bool valid_read_req(uint64_t offset, const void* buffer, uint32_t length,
                           uint32_t align, uint32_t narrow_align) noexcept {
    if (buffer == nullptr || length == 0 || align == 0) return false;
#if defined(_WIN32)
    const uint64_t max_off = static_cast<uint64_t>((std::numeric_limits<int64_t>::max)());
#else
    const uint64_t max_off = std::min<uint64_t>(
        static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()),
        static_cast<uint64_t>((std::numeric_limits<off_t>::max)()));
#endif
    if (offset > max_off || static_cast<uint64_t>(length) > max_off - offset) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(buffer);
    if (static_cast<uintptr_t>(length) > (std::numeric_limits<uintptr_t>::max)() - addr) return false;
    if ((align & (align - 1u)) == 0u) {
        const uint64_t mask = static_cast<uint64_t>(align - 1u);
        const bool narrow_ok = narrow_align != 0u && (narrow_align & (narrow_align - 1u)) == 0u;
        const uint64_t data_mask = narrow_ok ? static_cast<uint64_t>(narrow_align - 1u) : mask;
        const uint64_t data = offset | static_cast<uint64_t>(length);
        const uint64_t address = static_cast<uint64_t>(addr);
        return ((data & data_mask) | (address & mask)) == 0u;
    }
    return (offset % align) == 0 && (length % align) == 0 && (addr % align) == 0;
}
const char* batch_error(const ReadReq* reqs, int count, uint32_t align, uint32_t narrow_align = 0) noexcept {
    if (reqs == nullptr) return "DirectFile: null batch";
    for (int i = 0; i < count; ++i) {
        const ReadReq& req = reqs[i];
        if (req.tag == DirectFile::WAKE_TAG) return "DirectFile: reserved wake tag";
        if (!valid_read_req(req.offset, req.buffer, req.length, align, narrow_align)) return "DirectFile: unaligned request";
    }
    return nullptr;
}
}  // namespace

#if defined(_WIN32)
// ------------------------------------------------------------------------------------------------ Windows
namespace {
constexpr ULONG_PTR kWakeKey = 0;
constexpr ULONG_PTR kImmediateNudgeKey = 1;

/// One in-flight request. The OVERLAPPED must be the first member so a completion packet's OVERLAPPED*
/// converts back to the request.
struct Req {
    OVERLAPPED ov;
    uint64_t tag;
};
}  // namespace

struct DirectFile::Impl {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE port = nullptr;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    std::mutex mu;                      // everything below
    std::deque<Req*> free_reqs;
    std::vector<Req*> all_reqs;
    std::deque<Completion> immediate;   // requests that completed without a port packet (EOF) or failed
    std::deque<Pending> queue;          // submitted, not yet issued
    std::condition_variable cv;
    bool stop = false;
    std::atomic<int> in_flight{0};
    std::vector<std::thread> pool;

    Req* take() {
        if (free_reqs.empty()) {
            Req* r = new Req();
            all_reqs.push_back(r);
            return r;
        }
        Req* r = free_reqs.front();
        free_reqs.pop_front();
        return r;
    }

    void issue(const Pending& p) {
        Req* r;
        {
            std::lock_guard<std::mutex> lk(mu);
            r = take();
        }
        std::memset(&r->ov, 0, sizeof r->ov);
        r->ov.Offset = static_cast<DWORD>(p.offset & 0xFFFFFFFFull);
        r->ov.OffsetHigh = static_cast<DWORD>(p.offset >> 32);
        r->tag = p.tag;
        in_flight.fetch_add(1, std::memory_order_acq_rel);
        if (!ReadFile(file, p.buffer, p.length, nullptr, &r->ov)) {
            const DWORD e = GetLastError();
            if (e != ERROR_IO_PENDING) {
                in_flight.fetch_sub(1, std::memory_order_acq_rel);
                std::lock_guard<std::mutex> lk(mu);
                free_reqs.push_back(r);
                // at or past end of file: a zero-byte completion; anything else: a failed one
                immediate.push_back(Completion{p.tag, 0, e == ERROR_HANDLE_EOF});
                PostQueuedCompletionStatus(port, 0, kImmediateNudgeKey, nullptr);   // wake a waiter without emitting WAKE_TAG
            }
        }
    }

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            Pending p = std::move(queue.front());
            queue.pop_front();
            lk.unlock();
            issue(p);
            lk.lock();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() {
    close();
    // Only delete Req* pointers already returned to free_reqs; any Req* still
    // in-flight after a close() timeout must remain alive so the Windows kernel
    // never writes into freed OVERLAPPED memory.
    for (Req* r : impl_->free_reqs) delete r;
    impl_->free_reqs.clear();
    impl_->all_reqs.clear();
    delete impl_;
}

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    const int wlen = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (wlen <= 0) {
        err = "DirectFile: invalid UTF-8 path " + path;
        return false;
    }
    std::wstring wpath(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wlen);
    // NO_BUFFERING: the cache manager never holds these pages, so the table cannot grow into RAM.
    // RANDOM_ACCESS: no read-ahead. OVERLAPPED: many reads in flight, completed through the port below.
    impl_->file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (impl_->file == INVALID_HANDLE_VALUE) {
        err = "DirectFile: cannot open " + path + " (error " + std::to_string(GetLastError()) + ")";
        return false;
    }
    LARGE_INTEGER sz;
    if (!GetFileSizeEx(impl_->file, &sz) || sz.QuadPart < 0) {
        err = "DirectFile: cannot size " + path;
        close();
        return false;
    }
    impl_->size = static_cast<uint64_t>(sz.QuadPart);
    FILE_STORAGE_INFO fsi{};
    if (GetFileInformationByHandleEx(impl_->file, FileStorageInfo, &fsi, sizeof(fsi))) {
        impl_->sector_align = round_up_sector_alignment(fsi.LogicalBytesPerSector,
                                                        fsi.PhysicalBytesPerSectorForAtomicity);
    } else {
        impl_->sector_align = alignment();
    }
    impl_->port = CreateIoCompletionPort(impl_->file, nullptr, 0, 1);
    if (impl_->port == nullptr) {
        err = "DirectFile: CreateIoCompletionPort failed (error " + std::to_string(GetLastError()) + ")";
        close();
        return false;
    }
    // Completions of reads that finish synchronously are still queued to the port, so every issued read
    // produces exactly one packet; `wait` is the only completion path.
    const int n = io_threads(4);
    try {
        impl_->pool.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
        }
    } catch (const std::exception& e) {
        close();
        err = std::string("DirectFile: failed to start I/O worker threads: ") + e.what();
        return false;
    }
    return true;
}

void DirectFile::close() {
    impl_->stop_pool();
    if (impl_->file != INVALID_HANDLE_VALUE) {
        (void) CancelIoEx(impl_->file, nullptr);
        if (impl_->port != nullptr) {
            DWORD bytes = 0;
            ULONG_PTR key = 0;
            LPOVERLAPPED ov = nullptr;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1000);
            while (impl_->in_flight.load(std::memory_order_acquire) > 0) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) break;
                const DWORD rem_ms = static_cast<DWORD>(
                    std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
                ov = nullptr;
                const BOOL ok = GetQueuedCompletionStatus(impl_->port, &bytes, &key, &ov, rem_ms > 0 ? rem_ms : 1);
                if (ov != nullptr) {
                    impl_->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                    std::lock_guard<std::mutex> lk(impl_->mu);
                    impl_->free_reqs.push_back(reinterpret_cast<Req*>(ov));
                } else if (!ok && GetLastError() == WAIT_TIMEOUT) {
                    break;
                }
            }
            for (;;) {
                ov = nullptr;
                const BOOL ok = GetQueuedCompletionStatus(impl_->port, &bytes, &key, &ov, 0);
                if (ov != nullptr) {
                    impl_->in_flight.fetch_sub(1, std::memory_order_acq_rel);
                    std::lock_guard<std::mutex> lk(impl_->mu);
                    impl_->free_reqs.push_back(reinterpret_cast<Req*>(ov));
                } else if (!ok) {
                    break;
                }
            }
        }
    }
    HANDLE port_to_close = nullptr;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        port_to_close = impl_->port;
        impl_->port = nullptr;
    }
    if (port_to_close != nullptr) CloseHandle(port_to_close);
    if (impl_->file != INVALID_HANDLE_VALUE) CloseHandle(impl_->file);
    impl_->file = INVALID_HANDLE_VALUE;
    impl_->in_flight.store(0, std::memory_order_release);
    impl_->size = 0;
    impl_->sector_align = alignment();
    impl_->immediate.clear();
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->file != INVALID_HANDLE_VALUE; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }
uint32_t DirectFile::enable_subpage_reads() { return 0; }

int DirectFile::submit_batch(const ReadReq* reqs, int count, std::string& err) {
    if (count <= 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    if (const char* reason = batch_error(reqs, count, impl_->sector_align)) {
        err = reason;
        return 0;
    }
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (int i = 0; i < count; ++i) {
            impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag, {}});
        }
    }
    if (count == 1) impl_->cv.notify_one();
    else impl_->cv.notify_all();
    return count;
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (out == nullptr || max <= 0) return 0;
    int n = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        while (n < max && !impl_->immediate.empty()) {
            out[n++] = impl_->immediate.front();
            impl_->immediate.pop_front();
        }
    }
    if (n == max || !is_open()) return n;
    OVERLAPPED_ENTRY entries[64];
    const ULONG want = static_cast<ULONG>(max - n < 64 ? max - n : 64);
    ULONG got = 0;
    const DWORD t = timeout_ms < 0 ? INFINITE : static_cast<DWORD>(timeout_ms);
    if (!GetQueuedCompletionStatusEx(impl_->port, entries, want, &got, n > 0 ? 0 : t, FALSE)) return n;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (ULONG i = 0; i < got; ++i) {
        if (entries[i].lpOverlapped == nullptr) {          // a wake() packet or an immediate completion's nudge
            while (n < max && !impl_->immediate.empty()) {
                out[n++] = impl_->immediate.front();
                impl_->immediate.pop_front();
            }
            if (entries[i].lpCompletionKey == kWakeKey) {
                const Completion wake_c{WAKE_TAG, 0, true};
                if (n < max) out[n++] = wake_c;
                else impl_->immediate.push_back(wake_c);
            }
            continue;
        }
        Req* r = reinterpret_cast<Req*>(entries[i].lpOverlapped);
        impl_->in_flight.fetch_sub(1, std::memory_order_acq_rel);
        const uint32_t status = static_cast<uint32_t>(r->ov.Internal);   // an NTSTATUS
        Completion c;
        c.tag = r->tag;
        c.bytes = entries[i].dwNumberOfBytesTransferred;
        // STATUS_END_OF_FILE (0xC0000011) is a legal short read at the table's last page.
        c.ok = status == 0 || status == 0xC0000011u;
        if (n < max) out[n++] = c;
        else impl_->immediate.push_back(c);
        impl_->free_reqs.push_back(r);
    }
    return n;
}

void DirectFile::wake() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->port != nullptr) PostQueuedCompletionStatus(impl_->port, 0, kWakeKey, nullptr);
}

#else
// ------------------------------------------------------------------------------------------------ POSIX / Linux
// Wave 22: On Linux, prefer native kernel AIO (SYS_io_setup / SYS_io_submit / SYS_io_getevents / SYS_io_destroy,
// zero external libaio dependency) over O_RDONLY | O_DIRECT with an eventfd + IOCB_CMD_POLL wakeup so there are
// zero background I/O threads and zero mutex contention on the read hot path. If kernel AIO is unavailable
// (e.g., restricted container/seccomp or older kernel without IOCB_CMD_POLL), fall back automatically to the
// POSIX pread thread pool. Contiguous aligned batch reads are transparently coalesced while preserving 1:1
// per-request Completion delivery.
#if defined(__linux__)
namespace {
inline long sys_io_setup(unsigned nr_events, aio_context_t* ctx) noexcept {
    return syscall(SYS_io_setup, nr_events, ctx);
}
inline long sys_io_destroy(aio_context_t ctx) noexcept {
    return syscall(SYS_io_destroy, ctx);
}
inline long sys_io_submit(aio_context_t ctx, long nr, struct iocb** iocbpp) noexcept {
    return syscall(SYS_io_submit, ctx, nr, iocbpp);
}
inline long sys_io_getevents(aio_context_t ctx, long min_nr, long nr, struct io_event* events,
                             struct timespec* timeout) noexcept {
    return syscall(SYS_io_getevents, ctx, min_nr, nr, events, timeout);
}
inline bool aio_disabled_by_env() noexcept {
    const char* v = std::getenv("STRATA_AIO_DISABLE");
    if (v == nullptr || v[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end != v && *end == '\0') return errno != ERANGE && parsed != 0;
    if (std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return true;
}

inline uint32_t clamp_aio_res_u32(int64_t res) noexcept {
    if (res <= 0) return 0u;
    const uint64_t u = static_cast<uint64_t>(res);
    return u > (std::numeric_limits<uint32_t>::max)()
               ? (std::numeric_limits<uint32_t>::max)()
               : static_cast<uint32_t>(u);
}

struct CoalescedAioOp {
    struct iocb cb{};
    std::vector<CoalescedSub> subs;
};
}  // namespace
#endif

struct DirectFile::Impl {
    int fd = -1;
    uint64_t size = 0;
    uint32_t sector_align = 4096;
    uint32_t subpage_cap = 0;
    uint32_t subpage_align = 0;

#if defined(__linux__)
    std::atomic<bool> use_aio{false};
    aio_context_t aio_ctx = 0;
    int wake_efd = -1;
    std::mutex wake_mu;         // only touched on wake() / WAKE_TAG reap / close(), never on read submit/reap
    bool wake_pending = false;
    std::atomic<bool> wake_armed{false};
    std::mutex aio_reaped_mu;   // only touched on EAGAIN reap / coalesced ops / wait drain / close
    std::atomic<bool> has_aio_reaped{false};
    std::deque<Completion> aio_reaped;
    std::atomic<uint32_t> active_coalesced{0};
    std::unordered_map<uint64_t, std::unique_ptr<CoalescedAioOp>> coalesced_ops;

    std::unique_ptr<CoalescedAioOp> take_coalesced_op(uint64_t obj_key) noexcept {
        if (active_coalesced.load(std::memory_order_acquire) == 0) return nullptr;
        std::lock_guard<std::mutex> rlk(aio_reaped_mu);
        const auto it = coalesced_ops.find(obj_key);
        if (it == coalesced_ops.end()) return nullptr;
        std::unique_ptr<CoalescedAioOp> op = std::move(it->second);
        coalesced_ops.erase(it);
        active_coalesced.fetch_sub(1, std::memory_order_release);
        return op;
    }

    int reap_aio_events_for_eagain() noexcept {
        constexpr int kReapBatch = 64;
        struct io_event evs[kReapBatch];
        struct timespec ts{0, 10000000L};  // 10 ms wait for at least 1 completion to free ring slots
        long got = 0;
        do {
            got = sys_io_getevents(aio_ctx, 1L, kReapBatch, evs, &ts);
        } while (got < 0 && errno == EINTR);
        if (got <= 0) return 0;
        std::vector<Completion> tmp;
        tmp.reserve(static_cast<size_t>(got));
        for (long i = 0; i < got; ++i) {
            const uint64_t tag = static_cast<uint64_t>(evs[i].data);
            if (tag == DirectFile::WAKE_TAG) {
                {
                    std::lock_guard<std::mutex> lk(wake_mu);
                    if (wake_efd >= 0) {
                        uint64_t v = 0;
                        ssize_t r = 0;
                        do {
                            r = ::read(wake_efd, &v, sizeof(v));
                        } while (r < 0 && errno == EINTR);
                        wake_pending = false;
                        (void) arm_wake_locked();
                    }
                }
                tmp.push_back(Completion{DirectFile::WAKE_TAG, 0, true});
                continue;
            }
            const int64_t res = static_cast<int64_t>(evs[i].res);
            if (auto cop = take_coalesced_op(static_cast<uint64_t>(evs[i].obj))) {
                if (res < 0) {
                    for (const CoalescedSub& s : cop->subs) tmp.push_back(Completion{s.tag, 0u, false});
                } else {
                    uint64_t rem = static_cast<uint64_t>(res);
                    for (const CoalescedSub& s : cop->subs) {
                        const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(rem, s.length));
                        rem -= take;
                        tmp.push_back(Completion{s.tag, take, true});
                    }
                }
            } else {
                tmp.push_back(Completion{tag, clamp_aio_res_u32(res), res >= 0});
            }
        }
        if (!tmp.empty()) {
            std::lock_guard<std::mutex> rlk(aio_reaped_mu);
            for (const Completion& c : tmp) aio_reaped.push_back(c);
            has_aio_reaped.store(true, std::memory_order_release);
        }
        return static_cast<int>(tmp.size());
    }

    bool arm_wake_locked() noexcept {
        if (wake_efd < 0 || aio_ctx == 0) {
            wake_armed.store(false, std::memory_order_release);
            return false;
        }
        struct iocb cb{};
        cb.aio_lio_opcode = IOCB_CMD_POLL;
        cb.aio_fildes = static_cast<uint32_t>(wake_efd);
        cb.aio_buf = static_cast<uint64_t>(POLLIN);
        cb.aio_data = DirectFile::WAKE_TAG;
        struct iocb* ptrs[1] = {&cb};
        for (;;) {
            const long r = sys_io_submit(aio_ctx, 1, ptrs);
            if (r == 1) {
                wake_armed.store(true, std::memory_order_release);
                return true;
            }
            if (r < 0 && errno == EINTR) continue;
            wake_armed.store(false, std::memory_order_release);
            return false;
        }
    }

    bool init_aio() noexcept {
        if (aio_disabled_by_env()) return false;
        aio_context_t ctx = 0;
        // 512 events handles high-depth NVMe batches; retry with 128 if fs.aio-max-nr is tight.
        if (sys_io_setup(512u, &ctx) != 0) {
            ctx = 0;
            if (sys_io_setup(128u, &ctx) != 0) return false;
        }
        const int efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (efd < 0) {
            sys_io_destroy(ctx);
            return false;
        }
        aio_ctx = ctx;
        wake_efd = efd;
        wake_pending = false;
        if (!arm_wake_locked()) {
            // Kernel lacks IOCB_CMD_POLL (< 4.18) or seccomp blocked io_submit: fall back to POSIX pool.
            ::close(wake_efd);
            wake_efd = -1;
            sys_io_destroy(aio_ctx);
            aio_ctx = 0;
            return false;
        }
        use_aio.store(true, std::memory_order_release);
        return true;
    }

    void destroy_aio() noexcept {
        use_aio.store(false, std::memory_order_release);
        wake_armed.store(false, std::memory_order_release);
        if (aio_ctx != 0) {
            sys_io_destroy(aio_ctx);
            aio_ctx = 0;
        }
        {
            std::lock_guard<std::mutex> lk(wake_mu);
            if (wake_efd >= 0) {
                ::close(wake_efd);
                wake_efd = -1;
            }
            wake_pending = false;
        }
        {
            std::lock_guard<std::mutex> rlk(aio_reaped_mu);
            aio_reaped.clear();
            has_aio_reaped.store(false, std::memory_order_release);
            coalesced_ops.clear();
            active_coalesced.store(0, std::memory_order_release);
        }
    }
#endif

    // POSIX pread thread pool (macOS / BSD, and automatic fallback on Linux if kernel AIO fails).
    std::mutex mu;
    std::condition_variable cv_work, cv_done;
    std::deque<Pending> queue;
    // Reserve one entry per accepted request *before* issuing reads.
    // The ready prefix is in completion order. A worker cannot allocate
    // while publishing, and wake() never competes for a reserved entry.
    std::deque<Completion> done;
    size_t ready_count = 0;
    size_t wake_count = 0;
    bool stop = false;
    std::vector<std::thread> pool;

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            Pending p = std::move(queue.front());
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = (fd >= 0);
            const uint32_t data_align = subpage_align ? subpage_align : sector_align;
            while (ok && total < p.length) {
                const uint32_t rem = p.length - total;
                ssize_t got = -1;
                do {
                    got = ::pread(fd, static_cast<uint8_t*>(p.buffer) + total, rem,
                                  static_cast<off_t>(p.offset + total));
                } while (got < 0 && errno == EINTR);
                if (got < 0) {
                    ok = false;
                    break;
                }
                if (got == 0) break;  // EOF
                const size_t got_sz = static_cast<size_t>(got);
                total += static_cast<uint32_t>(got_sz > rem ? rem : got_sz);
                // Stop at EOF or an unaligned tail so we never issue an unaligned O_DIRECT pread.
                if (p.offset + total >= size ||
                    (data_align > 0 && ((data_align & (data_align - 1u)) == 0u
                                            ? (total & (data_align - 1u)) != 0u
                                            : (total % data_align) != 0u))) {
                    break;
                }
            }
            // Use the lock needed for the next dequeue to publish this
            // completion too, instead of acquiring the same mutex twice.
            lk.lock();
            if (p.subs.empty()) {
                done[ready_count++] = Completion{p.tag, ok ? total : 0u, ok};
            } else if (!ok) {
                for (const CoalescedSub& s : p.subs) {
                    done[ready_count++] = Completion{s.tag, 0u, false};
                }
            } else {
                uint32_t rem = total;
                for (const CoalescedSub& s : p.subs) {
                    const uint32_t take = std::min(rem, s.length);
                    rem -= take;
                    done[ready_count++] = Completion{s.tag, take, true};
                }
            }
            cv_done.notify_one();
        }
    }

    void stop_pool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        cv_done.notify_all();
        for (std::thread& t : pool) t.join();
        pool.clear();
        stop = false;
    }
};

DirectFile::DirectFile() : impl_(new Impl) {}
DirectFile::~DirectFile() { close(); delete impl_; }

bool DirectFile::open(const std::string& path, std::string& err) {
    close();
    if (path.empty()) { err = "DirectFile: empty path"; return false; }
#if defined(__APPLE__)   // macOS has no O_DIRECT: F_NOCACHE keeps the reads out of the unified buffer cache
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (impl_->fd >= 0 && fcntl(impl_->fd, F_NOCACHE, 1) != 0) {
        const int saved_err = errno;
        ::close(impl_->fd);
        impl_->fd = -1;
        errno = saved_err;
    }
#else
    // Strict read-only NVMe direct I/O (0 B SSD writes, O_DIRECT bypasses page cache, O_CLOEXEC prevents fd leak).
    impl_->fd = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
#endif
    if (impl_->fd < 0) { err = "DirectFile: cannot open " + path + " (" + std::strerror(errno) + ")"; return false; }
#if defined(__linux__)
    (void) ::posix_fadvise(impl_->fd, 0, 0, POSIX_FADV_RANDOM);
#endif
    struct stat st{};
    if (fstat(impl_->fd, &st) != 0 || st.st_size < 0) { err = "DirectFile: cannot size " + path; close(); return false; }
    impl_->size = static_cast<uint64_t>(st.st_size);
#if defined(__linux__) && defined(STATX_DIOALIGN)
    struct statx stx{};
    unsigned statx_mask = STATX_DIOALIGN;
#if defined(STATX_DIO_READ_ALIGN)
    statx_mask |= STATX_DIO_READ_ALIGN;
#endif
    int rc = statx(impl_->fd, "", AT_EMPTY_PATH, statx_mask, &stx);
    if (rc != 0 && statx_mask != STATX_DIOALIGN)
        rc = statx(impl_->fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &stx);
    if (rc == 0 && (stx.stx_mask & STATX_DIOALIGN) != 0) {
        impl_->sector_align = round_up_sector_alignment(stx.stx_dio_offset_align, stx.stx_dio_mem_align);
        uint32_t read_align = stx.stx_dio_offset_align;
#if defined(STATX_DIO_READ_ALIGN)
        if ((stx.stx_mask & STATX_DIO_READ_ALIGN) && stx.stx_dio_read_offset_align)
            read_align = stx.stx_dio_read_offset_align;
#endif
        if (impl_->sector_align == alignment())
            impl_->subpage_cap = direct_subpage_alignment(read_align, stx.stx_dio_mem_align);
    } else {
        impl_->sector_align = alignment();
    }
#else
    impl_->sector_align = alignment();
#endif

#if defined(__linux__)
    if (impl_->init_aio()) return true;
#endif

    const int n = io_threads(16);
    try {
        impl_->pool.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i)
            impl_->pool.emplace_back([this] { strata::aux_cpus::pin_current_thread(); impl_->worker(); });
    } catch (const std::exception& e) {
        close();   // join the workers already created, then release the file
        err = std::string("DirectFile: cannot start I/O workers: ") + e.what();
        return false;
    }
    return true;
}

void DirectFile::close() {
#if defined(__linux__)
    if (impl_->use_aio.load(std::memory_order_acquire) || impl_->aio_ctx != 0 || impl_->wake_efd >= 0) impl_->destroy_aio();
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) ::close(impl_->fd);
    impl_->fd = -1;
    impl_->size = 0;
    impl_->sector_align = alignment();
    impl_->subpage_cap = impl_->subpage_align = 0;
    impl_->done.clear();
    impl_->ready_count = impl_->wake_count = 0;
    impl_->queue.clear();
}

bool DirectFile::is_open() const { return impl_->fd >= 0; }
uint64_t DirectFile::size() const { return impl_->size; }
uint32_t DirectFile::sector_alignment() const { return impl_->sector_align; }
uint32_t DirectFile::enable_subpage_reads() {
    impl_->subpage_align = impl_->subpage_cap;
    return impl_->subpage_align;
}

int DirectFile::submit_batch(const ReadReq* reqs, int count, std::string& err) {
    if (count <= 0) return 0;
    if (!is_open()) { err = "DirectFile: not open"; return 0; }
    if (const char* reason = batch_error(reqs, count, impl_->sector_align, impl_->subpage_align)) {
        err = reason;
        return 0;
    }

#if defined(__linux__)
    if (impl_->use_aio.load(std::memory_order_acquire)) {
        constexpr int kMaxChunk = 128;
        alignas(64) struct iocb cbs[kMaxChunk];
        struct iocb* ptrs[kMaxChunk];
        int op_sub_counts[kMaxChunk];
        uint64_t op_coalesced_keys[kMaxChunk];
        const uint32_t fildes = static_cast<uint32_t>(impl_->fd);
        int submitted = 0;
        int idx = 0;
        while (idx < count) {
            int op_count = 0;
            int stack_cb_count = 0;
            auto cleanup_unsubmitted = [&](int from) {
                bool any = false;
                for (int j = from; j < op_count; ++j) {
                    if (op_coalesced_keys[j] != 0) {
                        any = true;
                        break;
                    }
                }
                if (!any) return;
                std::lock_guard<std::mutex> rlk(impl_->aio_reaped_mu);
                for (int j = from; j < op_count; ++j) {
                    if (op_coalesced_keys[j] != 0) {
                        if (impl_->coalesced_ops.erase(op_coalesced_keys[j]) > 0) {
                            impl_->active_coalesced.fetch_sub(1, std::memory_order_release);
                        }
                    }
                }
            };
            try {
                while (idx < count && op_count < kMaxChunk) {
#if defined(__x86_64__)
                    if (idx + 4 < count) _mm_prefetch(reinterpret_cast<const char*>(&reqs[idx + 4]), _MM_HINT_T0);
#endif
                    const int run_start = idx;
                    uint32_t run_bytes = reqs[run_start].length;
                    int run_end = run_start + 1;
                    while (run_end < count && can_coalesce_req(reqs[run_end - 1], reqs[run_end], run_bytes)) {
                        run_bytes += reqs[run_end].length;
                        ++run_end;
                    }
                    const int run_len = run_end - run_start;
                    if (run_len == 1) {
                        const ReadReq& r = reqs[run_start];
                        struct iocb& cb = cbs[stack_cb_count++];
                        std::memset(&cb, 0, sizeof(cb));
                        cb.aio_data = r.tag;
                        cb.aio_lio_opcode = IOCB_CMD_PREAD;
                        cb.aio_fildes = fildes;
                        cb.aio_buf = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(r.buffer));
                        cb.aio_nbytes = r.length;
                        cb.aio_offset = static_cast<int64_t>(r.offset);
                        ptrs[op_count] = &cb;
                        op_sub_counts[op_count] = 1;
                        op_coalesced_keys[op_count] = 0;
                    } else {
                        auto cop = std::make_unique<CoalescedAioOp>();
                        cop->subs.reserve(static_cast<size_t>(run_len));
                        for (int j = run_start; j < run_end; ++j) {
                            cop->subs.push_back(CoalescedSub{reqs[j].tag, reqs[j].length});
                        }
                        const ReadReq& first = reqs[run_start];
                        cop->cb.aio_data = first.tag;
                        cop->cb.aio_lio_opcode = IOCB_CMD_PREAD;
                        cop->cb.aio_fildes = fildes;
                        cop->cb.aio_buf = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(first.buffer));
                        cop->cb.aio_nbytes = run_bytes;
                        cop->cb.aio_offset = static_cast<int64_t>(first.offset);
                        struct iocb* cb_ptr = &cop->cb;
                        const uint64_t key = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(cb_ptr));
                        {
                            std::lock_guard<std::mutex> rlk(impl_->aio_reaped_mu);
                            impl_->coalesced_ops.emplace(key, std::move(cop));
                            impl_->active_coalesced.fetch_add(1, std::memory_order_release);
                        }
                        ptrs[op_count] = cb_ptr;
                        op_sub_counts[op_count] = run_len;
                        op_coalesced_keys[op_count] = key;
                    }
                    ++op_count;
                    idx = run_end;
                }
            } catch (const std::exception&) {
                cleanup_unsubmitted(0);
                err = "DirectFile: AIO batch allocation failed";
                return submitted;
            }

            int off = 0;
            int eagain_retries = 0;
            constexpr int kMaxEagainRetries = 256;

            while (off < op_count) {
                const long n = sys_io_submit(impl_->aio_ctx, op_count - off, ptrs + off);
                if (n > 0) {
                    for (long k = 0; k < n; ++k) submitted += op_sub_counts[off + k];
                    off += static_cast<int>(n);
                    eagain_retries = 0;
                } else if (n < 0 && errno == EINTR) {
                    continue;
                } else if (n < 0 && errno == EAGAIN) {
                    if (impl_->reap_aio_events_for_eagain() > 0) {
                        eagain_retries = 0;
                        continue;
                    }
                    if (++eagain_retries <= kMaxEagainRetries) {
                        std::this_thread::yield();
                        continue;
                    }
                    cleanup_unsubmitted(off);
                    err = std::string("DirectFile: io_submit failed (") + std::strerror(EAGAIN) + ")";
                    return submitted;
                } else {
                    const int e = (n < 0) ? errno : EIO;
                    cleanup_unsubmitted(off);
                    err = std::string("DirectFile: io_submit failed (") + std::strerror(e) + ")";
                    return submitted;
                }
            }
        }
        return submitted;
    }
#endif

    size_t enqueued_ops = 0;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        const size_t previous = impl_->queue.size();
        const size_t outstanding = impl_->done.size();
        try {
            for (int i = 0; i < count; ++i) impl_->done.emplace_back();
            int i = 0;
            while (i < count) {
                const int run_start = i;
                uint32_t run_bytes = reqs[run_start].length;
                int run_end = run_start + 1;
                while (run_end < count && can_coalesce_req(reqs[run_end - 1], reqs[run_end], run_bytes)) {
                    run_bytes += reqs[run_end].length;
                    ++run_end;
                }
                if (run_end - run_start == 1) {
                    impl_->queue.push_back(Pending{reqs[run_start].offset, reqs[run_start].buffer,
                                                   reqs[run_start].length, reqs[run_start].tag, {}});
                } else {
                    Pending p{reqs[run_start].offset, reqs[run_start].buffer, run_bytes, reqs[run_start].tag, {}};
                    p.subs.reserve(static_cast<size_t>(run_end - run_start));
                    for (int j = run_start; j < run_end; ++j) {
                        p.subs.push_back(CoalescedSub{reqs[j].tag, reqs[j].length});
                    }
                    impl_->queue.push_back(std::move(p));
                }
                ++enqueued_ops;
                i = run_end;
            }
        } catch (const std::exception&) {
            // Nothing escaped to a worker while mu was held.
            while (impl_->queue.size() > previous) impl_->queue.pop_back();
            while (impl_->done.size() > outstanding) impl_->done.pop_back();
            err = "DirectFile: queue allocation failed";
            return 0;
        }
    }
    if (enqueued_ops == 1) impl_->cv_work.notify_one();
    else impl_->cv_work.notify_all();
    return count;
}

void DirectFile::wake() {
#if defined(__linux__)
    if (impl_->use_aio.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(impl_->wake_mu);
        if (impl_->wake_efd >= 0 && !impl_->wake_pending) {
            uint64_t one = 1;
            ssize_t r = 0;
            do {
                r = ::write(impl_->wake_efd, &one, sizeof(one));
            } while (r < 0 && errno == EINTR);
            if (r == static_cast<ssize_t>(sizeof(one)) || (r < 0 && errno == EAGAIN)) {
                impl_->wake_pending = true;
            }
        }
        return;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        if (impl_->fd < 0) return;
        ++impl_->wake_count;
    }
    impl_->cv_done.notify_one();
}

int DirectFile::wait(Completion* out, int max, int timeout_ms) {
    if (out == nullptr || max <= 0 || !is_open()) return 0;

#if defined(__linux__)
    if (impl_->use_aio.load(std::memory_order_acquire)) {
        if (impl_->has_aio_reaped.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> rlk(impl_->aio_reaped_mu);
            if (!impl_->aio_reaped.empty()) {
                int n = 0;
                while (n < max && !impl_->aio_reaped.empty()) {
                    out[n++] = impl_->aio_reaped.front();
                    impl_->aio_reaped.pop_front();
                }
                if (impl_->aio_reaped.empty()) {
                    impl_->has_aio_reaped.store(false, std::memory_order_release);
                }
                return n;
            }
            impl_->has_aio_reaped.store(false, std::memory_order_release);
        }
        if (!impl_->wake_armed.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(impl_->wake_mu);
            if (!impl_->wake_armed.load(std::memory_order_acquire)) (void) impl_->arm_wake_locked();
        }
        constexpr int kMaxEvents = 128;
        struct io_event evs[kMaxEvents];
        const long want = static_cast<long>(std::min(max, kMaxEvents));
        const long min_nr = (timeout_ms == 0) ? 0L : 1L;

        struct timespec ts{};
        struct timespec* ts_ptr = nullptr;
        std::chrono::steady_clock::time_point deadline{};
        if (timeout_ms == 0) {
            ts.tv_sec = 0;
            ts.tv_nsec = 0;
            ts_ptr = &ts;
        } else if (timeout_ms > 0) {
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
            ts.tv_sec = timeout_ms / 1000;
            ts.tv_nsec = static_cast<long>(timeout_ms % 1000) * 1000000L;
            ts_ptr = &ts;
        }

        long got = 0;
        for (;;) {
            got = sys_io_getevents(impl_->aio_ctx, min_nr, want, evs, ts_ptr);
            if (got >= 0) break;
            if (errno != EINTR) return 0;
            if (timeout_ms == 0) return 0;
            if (timeout_ms > 0) {
                const auto rem = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    deadline - std::chrono::steady_clock::now());
                if (rem.count() <= 0) return 0;
                ts.tv_sec = static_cast<time_t>(rem.count() / 1000000000LL);
                ts.tv_nsec = static_cast<long>(rem.count() % 1000000000LL);
            }
        }

        int n = 0;
        std::vector<Completion> overflow;
        auto push_comp = [&](const Completion& c) {
            if (n < max) out[n++] = c;
            else overflow.push_back(c);
        };
        for (long i = 0; i < got; ++i) {
            const uint64_t tag = static_cast<uint64_t>(evs[i].data);
            if (tag == WAKE_TAG) {
                {
                    std::lock_guard<std::mutex> lk(impl_->wake_mu);
                    if (impl_->wake_efd >= 0) {
                        uint64_t v = 0;
                        ssize_t r = 0;
                        do {
                            r = ::read(impl_->wake_efd, &v, sizeof(v));
                        } while (r < 0 && errno == EINTR);
                        impl_->wake_pending = false;
                        (void) impl_->arm_wake_locked();
                    }
                }
                push_comp(Completion{WAKE_TAG, 0, true});
                continue;
            }
            const int64_t res = static_cast<int64_t>(evs[i].res);
            if (auto cop = impl_->take_coalesced_op(static_cast<uint64_t>(evs[i].obj))) {
                if (res < 0) {
                    for (const CoalescedSub& s : cop->subs) push_comp(Completion{s.tag, 0u, false});
                } else {
                    uint64_t rem = static_cast<uint64_t>(res);
                    for (const CoalescedSub& s : cop->subs) {
                        const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(rem, s.length));
                        rem -= take;
                        push_comp(Completion{s.tag, take, true});
                    }
                }
            } else {
                push_comp(Completion{tag, clamp_aio_res_u32(res), res >= 0});
            }
        }
        if (!overflow.empty()) {
            std::lock_guard<std::mutex> rlk(impl_->aio_reaped_mu);
            for (const Completion& c : overflow) impl_->aio_reaped.push_back(c);
            impl_->has_aio_reaped.store(true, std::memory_order_release);
        }
        return n;
    }
#endif

    std::unique_lock<std::mutex> lk(impl_->mu);
    const auto ready = [&] { return impl_->ready_count || impl_->wake_count || impl_->stop; };
    if (!ready() && timeout_ms != 0) {
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    if (impl_->wake_count) {
        --impl_->wake_count;
        out[n++] = Completion{WAKE_TAG, 0, true};
    }
    while (n < max && impl_->ready_count) {
        --impl_->ready_count;
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}
#endif

}  // namespace strata::platform
