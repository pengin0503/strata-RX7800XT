// engine/src/platform/direct_file_rw_posix.cpp - POSIX/Linux O_DIRECT + io_uring backend for DirectFileRw.
//
// Ported from jesdga95/basalt PR #2705 (src/platform/direct_file_posix.cpp) with no external liburing
// dependency and no modifications to engine/include/strata/platform/direct_file.hpp.
#if !defined(_WIN32)
#include "direct_file_rw.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#if defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register) && \
    defined(IO_URING_OP_SUPPORTED)
#define STRATA_HAS_IO_URING 1
#endif
#endif
#endif

namespace strata::platform {
namespace {

constexpr uint32_t kDefaultRingEntries = 512u;
constexpr int kDefaultWorkers = 16;
constexpr int kMaxWorkers = 256;
constexpr int kMaxExclusiveRetries = 64;

std::atomic<uint64_t> g_exclusive_seq{0};

std::string errno_text(int code) {
    return "errno " + std::to_string(code) + ": " + std::strerror(code);
}

bool valid_workers(int workers, std::string& err) {
    if (workers >= 0 && workers <= kMaxWorkers) return true;
    err = "DirectFileRw: workers must be 0 (default) or 1..256";
    return false;
}

bool is_aligned_4k(uint64_t offset, const void* buf, uint64_t bytes) noexcept {
    constexpr uint64_t kMask = static_cast<uint64_t>(DirectFileRw::alignment() - 1u);
    return ((offset | bytes | static_cast<uint64_t>(reinterpret_cast<uintptr_t>(buf))) & kMask) == 0u;
}

bool valid_io_range(uint64_t offset, const void* buf, uint64_t bytes, bool direct) noexcept {
    if (buf == nullptr || bytes == 0) return false;
    const uint64_t max_off = std::min<uint64_t>(
        static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()),
        static_cast<uint64_t>((std::numeric_limits<off_t>::max)()));
    if (offset > max_off || bytes > max_off - offset) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(buf);
    if (bytes > (std::numeric_limits<uintptr_t>::max)() - addr) return false;
    if (direct && !is_aligned_4k(offset, buf, bytes)) return false;
    return true;
}

void update_size(std::atomic<uint64_t>& sz, uint64_t end_off) noexcept {
    uint64_t cur = sz.load(std::memory_order_acquire);
    while (cur < end_off && !sz.compare_exchange_weak(cur, end_off, std::memory_order_acq_rel)) {
    }
}

#if defined(STRATA_HAS_IO_URING)
bool uring_disabled_by_env() noexcept {
    const char* v = std::getenv("STRATA_IO_URING_DISABLE");
    if (v == nullptr || v[0] == '\0') return false;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
           std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0;
}
#endif

struct Pending {
    uint64_t offset = 0;
    void* buffer = nullptr;
    uint32_t length = 0;
    uint64_t tag = 0;
};

std::string join_dir_prefix(const std::string& dir, const std::string& prefix, uint64_t seq) {
    std::string base = dir.empty() ? std::string(".") : dir;
    if (base.back() != '/') base.push_back('/');
    return base + prefix + "-" + std::to_string(static_cast<unsigned long long>(::getpid())) + "-" +
           std::to_string(static_cast<unsigned long long>(seq)) + ".tmp";
}

}  // namespace

struct DirectFileRw::Impl {
    int fd = -1;
    bool direct = false;
    std::atomic<uint64_t> size{0};

    // POSIX pread thread pool fallback (and non-Linux hosts).
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::deque<Pending> queue;
    std::deque<Completion> done;
    bool stop = false;
    std::vector<std::thread> pool;

#if defined(STRATA_HAS_IO_URING)
    struct Uring {
        struct Req {
            uint64_t offset = 0;
            void* buffer = nullptr;
            uint32_t length = 0;
            uint32_t done = 0;
            uint64_t tag = 0;
        };

        bool active = false;
        int ring_fd = -1;
        int evfd = -1;
        void* sq_ptr = MAP_FAILED;
        void* cq_ptr = MAP_FAILED;
        void* sqe_ptr = MAP_FAILED;
        size_t sq_sz = 0;
        size_t cq_sz = 0;
        size_t sqe_sz = 0;
        uint32_t* sq_head = nullptr;
        uint32_t* sq_tail = nullptr;
        uint32_t* sq_mask = nullptr;
        uint32_t* sq_array = nullptr;
        struct io_uring_sqe* sqes = nullptr;
        uint32_t* cq_head = nullptr;
        uint32_t* cq_tail = nullptr;
        uint32_t* cq_mask = nullptr;
        struct io_uring_cqe* cqes = nullptr;
        uint32_t sq_cap = 0;
        uint32_t sq_tail_local = 0;
        uint32_t sq_pending = 0;
        size_t inflight_io = 0;
        int submit_error = 0;
        std::vector<Req> reqs;
        std::vector<uint32_t> free_ids;
        std::deque<uint32_t> overflow;
        std::deque<Completion> ready;
        std::mutex wake_mu;

        bool init(uint32_t entries) noexcept {
            if (uring_disabled_by_env()) return false;
            cleanup_resources();
            evfd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
            if (evfd < 0) return false;
            struct io_uring_params p{};
            ring_fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
            if (ring_fd < 0 || p.sq_entries < 4 || p.cq_entries < p.sq_entries) {
                cleanup_resources();
                return false;
            }
            // Probe IORING_OP_READ support and confirm io_uring_enter is permitted (seccomp/containers).
            alignas(io_uring_probe) uint8_t storage[sizeof(io_uring_probe) + 255 * sizeof(io_uring_probe_op)]{};
            auto* probe = reinterpret_cast<io_uring_probe*>(storage);
            if (::syscall(__NR_io_uring_register, ring_fd, IORING_REGISTER_PROBE, probe, 255) < 0 ||
                probe->ops_len <= IORING_OP_READ ||
                (probe->ops[IORING_OP_READ].flags & IO_URING_OP_SUPPORTED) == 0 ||
                ::syscall(__NR_io_uring_enter, ring_fd, 0, 0, 0, nullptr, 0) < 0) {
                cleanup_resources();
                return false;
            }
            sq_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
            cq_sz = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
            const bool single_mmap = (p.features & IORING_FEAT_SINGLE_MMAP) != 0;
            if (single_mmap) {
                if (cq_sz > sq_sz) sq_sz = cq_sz;
                cq_sz = sq_sz;
            }
            sq_ptr = ::mmap(nullptr, sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                            IORING_OFF_SQ_RING);
            if (sq_ptr == MAP_FAILED) {
                cleanup_resources();
                return false;
            }
            if (single_mmap) {
                cq_ptr = sq_ptr;
            } else {
                cq_ptr = ::mmap(nullptr, cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                                IORING_OFF_CQ_RING);
                if (cq_ptr == MAP_FAILED) {
                    cleanup_resources();
                    return false;
                }
            }
            sqe_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
            sqe_ptr = ::mmap(nullptr, sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd,
                             IORING_OFF_SQES);
            if (sqe_ptr == MAP_FAILED) {
                cleanup_resources();
                return false;
            }

            auto* sb = static_cast<uint8_t*>(sq_ptr);
            auto* cb = static_cast<uint8_t*>(cq_ptr);
            sq_head = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
            sq_tail = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
            sq_mask = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
            sq_array = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
            sqes = static_cast<struct io_uring_sqe*>(sqe_ptr);
            cq_head = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
            cq_tail = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
            cq_mask = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
            cqes = reinterpret_cast<struct io_uring_cqe*>(cb + p.cq_off.cqes);
            sq_cap = p.sq_entries;
            sq_tail_local = *sq_tail;
            sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            active = true;
            return true;
        }

        uint32_t sq_space() const noexcept {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            return sq_cap - (sq_tail_local - head);
        }

        void push_read_sqe(int file_fd, uint32_t id) noexcept {
            const uint32_t idx = sq_tail_local & *sq_mask;
            struct io_uring_sqe& sqe = sqes[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            const Req& r = reqs[id];
            sqe.opcode = IORING_OP_READ;
            sqe.fd = file_fd;
            sqe.off = r.offset + r.done;
            sqe.addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(static_cast<uint8_t*>(r.buffer) + r.done));
            sqe.len = r.length - r.done;
            sqe.user_data = static_cast<uint64_t>(id);
            sq_array[idx] = idx;
            ++sq_tail_local;
            ++sq_pending;
            ++inflight_io;
        }

        void fail(uint32_t id) {
            Req& req = reqs[id];
            ready.push_back(Completion{req.tag, 0u, false});
            free_ids.push_back(id);
        }

        void withdraw_pending(bool closing = false) {
            const uint32_t head = __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
            for (uint32_t at = head; at != sq_tail_local; ++at) {
                const uint32_t idx = sq_array[at & *sq_mask];
                if (!closing) fail(static_cast<uint32_t>(sqes[idx].user_data));
                --inflight_io;
            }
            sq_tail_local = head;
            sq_pending = 0;
            __atomic_store_n(sq_tail, head, __ATOMIC_RELEASE);
            if (!closing) {
                for (uint32_t id : overflow) fail(id);
            }
            overflow.clear();
        }

        void submit_pending() {
            if (sq_pending == 0) return;
            __atomic_store_n(sq_tail, sq_tail_local, __ATOMIC_RELEASE);
            while (sq_pending > 0) {
                const long r = ::syscall(__NR_io_uring_enter, ring_fd, sq_pending, 0, 0, nullptr, 0);
                const int e = r < 0 ? errno : EAGAIN;
                sq_pending = sq_tail_local - __atomic_load_n(sq_head, __ATOMIC_ACQUIRE);
                if (sq_pending == 0) return;
                if (r > 0 || e == EINTR) continue;
                if ((e == EAGAIN || e == EBUSY) && inflight_io > sq_pending) return;
                submit_error = e;
                withdraw_pending();
                return;
            }
        }

        void drain_evfd() {
            if (evfd < 0) return;
            uint64_t cnt = 0;
            ssize_t r;
            do {
                r = ::read(evfd, &cnt, sizeof(cnt));
            } while (r < 0 && errno == EINTR);
            if (r == static_cast<ssize_t>(sizeof(cnt)) && cnt > 0) {
                for (uint64_t i = 0; i < cnt; ++i) {
                    ready.push_back(Completion{DirectFileRw::WAKE_TAG, 0u, true});
                }
            }
        }

        void pump_overflow(int file_fd) {
            while (!overflow.empty() && sq_space() > 0 && inflight_io < sq_cap) {
                const uint32_t id = overflow.front();
                overflow.pop_front();
                push_read_sqe(file_fd, id);
            }
        }

        void reap_cqes(bool is_direct_mode, bool closing) {
            uint32_t head = *cq_head;
            const uint32_t tail = __atomic_load_n(cq_tail, __ATOMIC_ACQUIRE);
            const uint32_t mask = *cq_mask;
            while (head != tail) {
                const struct io_uring_cqe& cqe = cqes[head & mask];
                const uint64_t ud = cqe.user_data;
                const int32_t res = cqe.res;
                ++head;
                const uint32_t id = static_cast<uint32_t>(ud);
                if (inflight_io > 0) --inflight_io;
                Req& req = reqs[id];
                if (closing) continue;
                if (res < 0) {
                    const int err_no = -res;
                    if (err_no == EINTR && submit_error == 0) {
                        overflow.push_back(id);
                    } else {
                        ready.push_back(Completion{req.tag, 0u, false});
                        free_ids.push_back(id);
                    }
                } else if (res == 0) {
                    ready.push_back(Completion{req.tag, req.done, true});
                    free_ids.push_back(id);
                } else {
                    req.done += static_cast<uint32_t>(res);
                    if (req.done >= req.length ||
                        (is_direct_mode && (req.done % DirectFileRw::alignment()) != 0)) {
                        ready.push_back(Completion{req.tag, req.done, true});
                        free_ids.push_back(id);
                    } else if (submit_error != 0) {
                        fail(id);
                    } else {
                        overflow.push_back(id);
                    }
                }
            }
            __atomic_store_n(cq_head, head, __ATOMIC_RELEASE);
        }

        void close_ring(bool is_direct_mode) {
            if (!active) return;
            withdraw_pending(/*closing=*/true);
            while (inflight_io > 0) {
                reap_cqes(is_direct_mode, /*closing=*/true);
                if (inflight_io > 0) {
                    struct pollfd pfd{ring_fd, POLLIN, 0};
                    (void) ::poll(&pfd, 1, -1);
                }
            }
            cleanup_resources();
        }

        void cleanup_resources() noexcept {
            {
                std::lock_guard<std::mutex> lk(wake_mu);
                if (evfd >= 0) {
                    ::close(evfd);
                    evfd = -1;
                }
            }
            if (sqe_ptr != MAP_FAILED) {
                ::munmap(sqe_ptr, sqe_sz);
                sqe_ptr = MAP_FAILED;
            }
            if (cq_ptr != MAP_FAILED && cq_ptr != sq_ptr) {
                ::munmap(cq_ptr, cq_sz);
            }
            cq_ptr = MAP_FAILED;
            if (sq_ptr != MAP_FAILED) {
                ::munmap(sq_ptr, sq_sz);
                sq_ptr = MAP_FAILED;
            }
            if (ring_fd >= 0) {
                ::close(ring_fd);
                ring_fd = -1;
            }
            sq_sz = cq_sz = sqe_sz = 0;
            sq_head = sq_tail = sq_mask = sq_array = nullptr;
            sqes = nullptr;
            cq_head = cq_tail = cq_mask = nullptr;
            cqes = nullptr;
            sq_cap = sq_tail_local = sq_pending = 0;
            inflight_io = 0;
            submit_error = 0;
            reqs.clear();
            free_ids.clear();
            overflow.clear();
            ready.clear();
            active = false;
        }
    } uring;
#endif

    void worker() {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            cv_work.wait(lk, [&] { return stop || !queue.empty(); });
            if (stop && queue.empty()) return;
            const Pending p = queue.front();
            queue.pop_front();
            lk.unlock();
            uint32_t total = 0;
            bool ok = true;
            auto* dst = static_cast<uint8_t*>(p.buffer);
            while (total < p.length) {
                const ssize_t got = ::pread(fd, dst + total, p.length - total, static_cast<off_t>(p.offset + total));
                if (got < 0) {
                    if (errno == EINTR) continue;
                    ok = false;
                    total = 0;
                    break;
                }
                if (got == 0) break;  // EOF
                total += static_cast<uint32_t>(got);
                if (direct && (total % DirectFileRw::alignment()) != 0) break;  // unaligned O_DIRECT tail is EOF
            }
            lk.lock();
            const bool was_empty = done.empty();
            done.push_back(Completion{p.tag, total, ok});
            if (was_empty) cv_done.notify_all();
        }
    }

    void stop_pool() {
        if (pool.empty()) return;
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

DirectFileRw::DirectFileRw() : impl_(new Impl) {}

DirectFileRw::~DirectFileRw() {
    close();
    delete impl_;
}

void* DirectFileRw::alloc_aligned(size_t bytes) {
    if (bytes == 0) return nullptr;
    constexpr size_t kAlign = static_cast<size_t>(alignment());
    if (bytes > (std::numeric_limits<size_t>::max)() - kAlign) return nullptr;
    void* p = nullptr;
    return ::posix_memalign(&p, kAlign, bytes) == 0 ? p : nullptr;
}

void DirectFileRw::free_aligned(void* p) {
    std::free(p);
}

bool DirectFileRw::create_rw(const std::string& path, std::string& err, int workers) {
    close();
    if (path.empty()) {
        err = "DirectFileRw: empty path";
        return false;
    }
    if (!valid_workers(workers, err)) return false;
    int flags = O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC;
    bool use_direct = false;
#if defined(O_DIRECT)
    flags |= O_DIRECT;
    use_direct = true;
#endif
    impl_->fd = ::open(path.c_str(), flags, 0600);
#if defined(O_DIRECT)
    if (impl_->fd < 0 && errno == EINVAL) {
        use_direct = false;
        impl_->fd = ::open(path.c_str(), flags & ~O_DIRECT, 0600);
    }
#endif
    if (impl_->fd < 0) {
        err = "DirectFileRw: cannot create " + path + " (" + errno_text(errno) + ")";
        return false;
    }
    impl_->direct = use_direct;
    return finish_open(path, err, workers);
}

bool DirectFileRw::create_rw_exclusive(const std::string& path, std::string& err, int workers) {
    err.clear();
    if (path.empty()) {
        err = "direct_file_rw: empty exclusive path";
        return false;
    }
    const size_t slash = path.find_last_of('/');
    const std::string dir = (slash == std::string::npos) ? std::string(".") : path.substr(0, slash == 0 ? 1 : slash);
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    return create_rw_exclusive(dir, base.empty() ? std::string("kv_disk") : base, err, workers);
}

bool DirectFileRw::create_rw_exclusive(const std::string& dir, const std::string& prefix, std::string& err,
                                       int workers) {
    close();
    if (!valid_workers(workers, err)) return false;
    const std::string safe_prefix = prefix.empty() ? std::string("strata-rw") : prefix;
    int base_flags = O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC;
    bool use_direct = false;
#if defined(O_DIRECT)
    base_flags |= O_DIRECT;
    use_direct = true;
#endif

    std::string chosen_path;
    int opened_fd = -1;
    for (int attempt = 0; attempt < kMaxExclusiveRetries; ++attempt) {
        const uint64_t seq = g_exclusive_seq.fetch_add(1, std::memory_order_relaxed);
        chosen_path = join_dir_prefix(dir, safe_prefix, seq);
        use_direct = false;
#if defined(O_DIRECT)
        use_direct = true;
#endif
        opened_fd = ::open(chosen_path.c_str(), base_flags, 0600);
#if defined(O_DIRECT)
        if (opened_fd < 0 && errno == EINVAL) {
            use_direct = false;
            opened_fd = ::open(chosen_path.c_str(), base_flags & ~O_DIRECT, 0600);
        }
#endif
        if (opened_fd >= 0) break;
        if (errno == EEXIST) continue;
        err = "DirectFileRw: cannot create exclusive file " + chosen_path + " (" + errno_text(errno) + ")";
        return false;
    }
    if (opened_fd < 0) {
        err = "DirectFileRw: exhausted retries creating exclusive file in " + dir;
        return false;
    }
    // Unlink immediately so crashed/killed processes leave zero scratch files behind.
    if (::unlink(chosen_path.c_str()) != 0) {
        const int e = errno;
        ::close(opened_fd);
        err = "DirectFileRw: cannot unlink " + chosen_path + " (" + errno_text(e) + ")";
        return false;
    }
    impl_->fd = opened_fd;
    impl_->direct = use_direct;
    return finish_open(chosen_path, err, workers);
}

bool DirectFileRw::finish_open(const std::string& label, std::string& err, int workers) {
    struct stat st{};
    if (::fstat(impl_->fd, &st) != 0 || st.st_size < 0) {
        err = "DirectFileRw: cannot stat " + label + " (" + errno_text(errno) + ")";
        close();
        return false;
    }
    impl_->size.store(static_cast<uint64_t>(st.st_size), std::memory_order_release);
#if defined(STRATA_HAS_IO_URING)
    if (impl_->uring.init(kDefaultRingEntries)) return true;
#endif
    const int n = workers == 0 ? kDefaultWorkers : workers;
    try {
        impl_->pool.reserve(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            impl_->pool.emplace_back([this] { impl_->worker(); });
        }
    } catch (const std::exception& e) {
        close();
        err = std::string("DirectFileRw: cannot start fallback worker pool: ") + e.what();
        return false;
    }
    return true;
}

void DirectFileRw::close() {
#if defined(STRATA_HAS_IO_URING)
    impl_->uring.close_ring(impl_->direct);
#endif
    impl_->stop_pool();
    if (impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }
    impl_->direct = false;
    impl_->size.store(0, std::memory_order_release);
    impl_->done.clear();
    impl_->queue.clear();
}

bool DirectFileRw::is_open() const {
    return impl_->fd >= 0;
}

bool DirectFileRw::is_direct() const {
    return is_open() && impl_->direct;
}

uint64_t DirectFileRw::size() const {
    return impl_->size.load(std::memory_order_acquire);
}

bool DirectFileRw::write_all(uint64_t offset, const void* buf, size_t bytes, std::string& err) {
    if (!is_open()) {
        err = "DirectFileRw: not open";
        return false;
    }
    if (!valid_io_range(offset, buf, static_cast<uint64_t>(bytes), impl_->direct)) {
        err = impl_->direct ? "DirectFileRw: unaligned or invalid O_DIRECT write request"
                            : "DirectFileRw: invalid write request";
        return false;
    }
    const auto* src = static_cast<const uint8_t*>(buf);
    size_t written = 0;
    while (written < bytes) {
        const ssize_t put = ::pwrite(impl_->fd, src + written, bytes - written, static_cast<off_t>(offset + written));
        if (put < 0) {
            if (errno == EINTR) continue;
            err = "DirectFileRw: write failed (" + errno_text(errno) + ")";
            return false;
        }
        if (put == 0) {
            err = "DirectFileRw: short write (0 bytes written)";
            return false;
        }
        written += static_cast<size_t>(put);
    }
    update_size(impl_->size, offset + static_cast<uint64_t>(bytes));
    return true;
}

bool DirectFileRw::read_all(uint64_t offset, void* buf, size_t bytes, size_t* bytes_read, std::string& err) {
    if (bytes_read != nullptr) *bytes_read = 0;
    if (!is_open()) {
        err = "DirectFileRw: not open";
        return false;
    }
    if (!valid_io_range(offset, buf, static_cast<uint64_t>(bytes), impl_->direct)) {
        err = impl_->direct ? "DirectFileRw: unaligned or invalid O_DIRECT read request"
                            : "DirectFileRw: invalid read request";
        return false;
    }
    auto* dst = static_cast<uint8_t*>(buf);
    size_t total = 0;
    while (total < bytes) {
        const ssize_t got = ::pread(impl_->fd, dst + total, bytes - total, static_cast<off_t>(offset + total));
        if (got < 0) {
            if (errno == EINTR) continue;
            if (bytes_read != nullptr) *bytes_read = total;
            err = "DirectFileRw: read failed (" + errno_text(errno) + ")";
            return false;
        }
        if (got == 0) break;  // Clean EOF short read
        total += static_cast<size_t>(got);
        if (impl_->direct && (total % alignment()) != 0) break;  // Unaligned O_DIRECT tail indicates EOF
    }
    if (bytes_read != nullptr) *bytes_read = total;
    return true;
}

bool DirectFileRw::truncate(uint64_t bytes, std::string& err) {
    if (!is_open()) {
        err = "DirectFileRw: not open";
        return false;
    }
    const uint64_t max_off = std::min<uint64_t>(
        static_cast<uint64_t>((std::numeric_limits<int64_t>::max)()),
        static_cast<uint64_t>((std::numeric_limits<off_t>::max)()));
    if (bytes > max_off) {
        err = "DirectFileRw: truncate size overflow";
        return false;
    }
    int rc = -1;
    do {
        rc = ::ftruncate(impl_->fd, static_cast<off_t>(bytes));
    } while (rc != 0 && errno == EINTR);
    if (rc != 0) {
        err = "DirectFileRw: truncate failed (" + errno_text(errno) + ")";
        return false;
    }
    impl_->size.store(bytes, std::memory_order_release);
    return true;
}

int DirectFileRw::submit_batch(const ReadReq* reqs, int count, std::string& err) {
    if (count <= 0) return 0;
    if (!is_open()) {
        err = "DirectFileRw: not open";
        return 0;
    }
    if (reqs == nullptr) {
        err = "DirectFileRw: null batch";
        return 0;
    }
    int accepted = 0;
    while (accepted < count) {
        const ReadReq& r = reqs[accepted];
        if (r.tag == WAKE_TAG) {
            err = "DirectFileRw: reserved wake tag";
            break;
        }
        if (!valid_io_range(r.offset, r.buffer, static_cast<uint64_t>(r.length), impl_->direct)) {
            err = impl_->direct ? "DirectFileRw: unaligned or invalid O_DIRECT read request"
                                : "DirectFileRw: invalid read request";
            break;
        }
        ++accepted;
    }
    if (accepted == 0) return 0;

#if defined(STRATA_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        if (u.submit_error != 0) {
            err = "DirectFileRw: io_uring submission failed (" + errno_text(u.submit_error) + ")";
            return 0;
        }
        for (int i = 0; i < accepted; ++i) {
            uint32_t id = 0;
            if (!u.free_ids.empty()) {
                id = u.free_ids.back();
                u.free_ids.pop_back();
            } else {
                id = static_cast<uint32_t>(u.reqs.size());
                u.reqs.emplace_back();
            }
            u.reqs[id] = Impl::Uring::Req{reqs[i].offset, reqs[i].buffer, reqs[i].length, 0u, reqs[i].tag};
            u.overflow.push_back(id);
        }
        u.pump_overflow(impl_->fd);
        u.submit_pending();
        return accepted;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        for (int i = 0; i < accepted; ++i) {
            impl_->queue.push_back(Pending{reqs[i].offset, reqs[i].buffer, reqs[i].length, reqs[i].tag});
        }
    }
    if (accepted == 1) impl_->cv_work.notify_one();
    else impl_->cv_work.notify_all();
    return accepted;
}

void DirectFileRw::wake() {
#if defined(STRATA_HAS_IO_URING)
    if (impl_->uring.active) {
        std::lock_guard<std::mutex> lk(impl_->uring.wake_mu);
        if (impl_->uring.evfd >= 0) {
            const uint64_t one = 1;
            ssize_t r;
            do {
                r = ::write(impl_->uring.evfd, &one, sizeof(one));
            } while (r < 0 && errno == EINTR);
            return;
        }
    }
#endif
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->done.push_back(Completion{WAKE_TAG, 0u, true});
    impl_->cv_done.notify_all();
}

int DirectFileRw::wait(Completion* out, int max, int timeout_ms) {
    if (out == nullptr || max <= 0 || !is_open()) return 0;
#if defined(STRATA_HAS_IO_URING)
    if (impl_->uring.active) {
        auto& u = impl_->uring;
        using clock = std::chrono::steady_clock;
        const auto deadline = clock::now() + std::chrono::milliseconds(std::max(0, timeout_ms));
        for (;;) {
            u.reap_cqes(impl_->direct, /*closing=*/false);
            u.pump_overflow(impl_->fd);
            u.submit_pending();
            if (u.ready.empty()) u.drain_evfd();
            if (!u.ready.empty()) {
                int n = 0;
                while (n < max && !u.ready.empty()) {
                    out[n++] = u.ready.front();
                    u.ready.pop_front();
                }
                return n;
            }
            if (*u.cq_head != __atomic_load_n(u.cq_tail, __ATOMIC_ACQUIRE)) continue;
            if (timeout_ms == 0) return 0;
            int timeout = -1;
            if (timeout_ms > 0) {
                const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - clock::now()).count();
                if (left <= 0) return 0;
                timeout = static_cast<int>(std::min<int64_t>(left, INT_MAX));
            }
            struct pollfd pfds[2]{{u.ring_fd, POLLIN, 0}, {u.evfd, POLLIN, 0}};
            const int r = ::poll(pfds, 2, timeout);
            if (r < 0 && errno != EINTR && errno != ENOMEM) return 0;
            if (r == 0) return 0;
        }
    }
#endif
    std::unique_lock<std::mutex> lk(impl_->mu);
    if (impl_->done.empty() && timeout_ms != 0) {
        auto ready = [&] { return !impl_->done.empty(); };
        if (timeout_ms < 0) impl_->cv_done.wait(lk, ready);
        else impl_->cv_done.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready);
    }
    int n = 0;
    while (n < max && !impl_->done.empty()) {
        out[n++] = impl_->done.front();
        impl_->done.pop_front();
    }
    return n;
}

}  // namespace strata::platform
#endif  // !defined(_WIN32)
