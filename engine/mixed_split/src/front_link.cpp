#include "strata/mixed_split/front_link.hpp"

#include <cstdio>
#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <chrono>
#include <cstring>
#include <poll.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>
#include <utility>
#include <type_traits>
#include <new>
#include <stdexcept>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "the front link's wire format is little-endian; both processes run on the same little-endian host"
#endif

namespace strata::mixed_split {
namespace {

constexpr size_t kHeader = 48;
constexpr uint32_t kImagesMagic = 0x31494653;   // "SFI1"
constexpr size_t kImagesHeader = 4 + 4 + 8 + 8 + 8 + 8;

using Clock = std::chrono::steady_clock;

struct Deadline {
    int timeout;
    Clock::time_point at;
    explicit Deadline(int timeout_ms)
        : timeout(timeout_ms), at(timeout_ms > 0 ? Clock::now() + std::chrono::milliseconds(timeout_ms)
                                                : Clock::time_point{}) {}
    // A zero timeout still permits data that is ready immediately, but
    // cannot wait for a nonblocking operation that already returned EAGAIN.
    bool expired() const { return timeout > 0 && Clock::now() >= at; }
    bool check(std::string& err) const {
        if (!expired()) return true;
        err = "front link: timed out";
        return false;
    }
    /// poll()'s timeout: ceiling of the remaining fraction, or no limit.
    int left() const {
        if (timeout <= 0) return timeout < 0 ? -1 : 0;
        const auto ms = std::chrono::ceil<std::chrono::milliseconds>(at - Clock::now()).count();
        return ms <= 0 ? 0 : (int) ms;
    }
};

bool wait_io(int fd, short events, const Deadline& d, std::string& err) {
    if (d.timeout == 0) { err = "front link: timed out"; return false; }
    for (;;) {
        if (!d.check(err)) return false;
        struct pollfd p {};
        p.fd = fd;
        p.events = events;
        const int rc = ::poll(&p, 1, d.left());
        if (rc > 0) return d.check(err);   // readable/writable, or hung up: the read or write reports it
        if (rc == 0) { err = "front link: timed out"; return false; }
        if (errno != EINTR) { err = std::string("front link: poll: ") + std::strerror(errno); return false; }
    }
}

template <typename T> void put(uint8_t*& p, T v) { std::memcpy(p, &v, sizeof v); p += sizeof v; }
template <typename T> T get(const uint8_t*& p) { T v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v; }

bool write_rest(int fd, const uint8_t* p, size_t n, const Deadline& d, std::string& err) {
    while (n > 0) {
        if (!d.check(err)) return false;
        // Optimistic nonblocking send avoids a redundant poll() syscall on ready
        // AF_UNIX sockets while preserving the exact deadline on partial writes.
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (!wait_io(fd, POLLOUT, d, err)) return false;
                continue;
            }
            err = std::string("front link: send: ") + std::strerror(errno);
            return false;
        }
        if (w == 0) { err = "front link: send made no progress"; return false; }
        p += w;
        n -= (size_t) w;
    }
    return d.check(err);
}

/// Reads exactly `n` bytes.  `eof_at_start` (may be null) is set when the peer closed before the first byte.
bool read_exact(int fd, uint8_t* p, size_t n, const Deadline& d, int* got_fd, bool* eof_at_start, std::string& err) {
    size_t have = 0;
    if (eof_at_start != nullptr) *eof_at_start = false;
    while (have < n) {
        if (!d.check(err)) return false;
        struct iovec iov {};
        iov.iov_base = p + have;
        iov.iov_len = n - have;
        alignas(struct cmsghdr) char ctl[CMSG_SPACE(sizeof(int))];
        struct msghdr msg {};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        if (got_fd != nullptr) { msg.msg_control = ctl; msg.msg_controllen = sizeof ctl; }
        // Only the header may carry a descriptor. With no control buffer
        // the kernel discards ancillary payload descriptors and sets CTRUNC;
        // inspecting that flag rejects a malformed frame without installing
        // an fd or doing any control-message iteration on the data path.
        const ssize_t r = ::recvmsg(fd, &msg, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (!wait_io(fd, POLLIN, d, err)) return false;
                continue;
            }
            err = std::string("front link: recv: ") + std::strerror(errno);
            return false;
        }
        if (got_fd == nullptr && (msg.msg_flags & MSG_CTRUNC)) {
            err = "front link: ancillary data inside payload";
            return false;
        }
        if (got_fd != nullptr) {
            bool invalid = (msg.msg_flags & MSG_CTRUNC) != 0;
            for (struct cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
                if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) continue;
                if (c->cmsg_len < CMSG_LEN(0)) { invalid = true; continue; }
                const size_t bytes = c->cmsg_len - CMSG_LEN(0);
                if (bytes != sizeof(int)) invalid = true;
                for (size_t off = 0; off + sizeof(int) <= bytes; off += sizeof(int)) {
                    int v = -1;
                    std::memcpy(&v, CMSG_DATA(c) + off, sizeof v);
                    if (*got_fd >= 0) {
                        (void) ::close(v);
                        invalid = true;
                    } else {
                        *got_fd = v;  // recv_frame_impl owns this descriptor even on error
                    }
                }
            }
            if (invalid) { err = "front link: invalid descriptor transfer"; return false; }
        }
        if (r == 0) {
            if (have == 0 && eof_at_start != nullptr) { *eof_at_start = true; return false; }
            err = "front link: the peer closed the socket inside a frame";
            return false;
        }
        have += (size_t) r;
    }
    return d.check(err);
}

bool send_frame_raw(int fd, Op op, uint64_t seq, int64_t a, int64_t b, int64_t c,
                    const uint8_t* payload, size_t payload_len, int pass_fd, int timeout_ms, std::string& err,
                    const uint8_t* payload2 = nullptr, size_t len2 = 0,
                    const uint8_t* payload3 = nullptr, size_t len3 = 0) {
    if ((payload_len && !payload) || (len2 && !payload2) || (len3 && !payload3)) {
        err = "front link: missing payload buffer"; return false;
    }
    if (payload_len > kLinkMaxPayload || len2 > kLinkMaxPayload - payload_len ||
        len3 > kLinkMaxPayload - payload_len - len2) {
        err = "front link: payload too large"; return false;
    }
    const size_t total_len = payload_len + len2 + len3;
    uint8_t head[kHeader];
    uint8_t* p = head;
    put<uint32_t>(p, kLinkMagic);
    put<uint16_t>(p, (uint16_t) op);
    put<uint16_t>(p, 0);
    put<uint64_t>(p, seq);
    put<int64_t>(p, a);
    put<int64_t>(p, b);
    put<int64_t>(p, c);
    put<uint32_t>(p, (uint32_t) total_len);
    put<uint32_t>(p, 0);
    const Deadline d(timeout_ms);
    size_t sent = 0;
    const uint8_t* segments[] = {head, payload, payload2, payload3};
    const size_t lengths[] = {kHeader, payload_len, len2, len3};
    if (pass_fd >= 0 || total_len > 0) {
        // Borrow the already-contiguous typed source segments, including
        // images crossing the position/embedding boundary. One sendmsg,
        // no full-size packing buffer or change to wire bytes.
        struct iovec iov[4] {};
        size_t niov = 0;
        for (size_t i = 0; i < 4; ++i) {
            if (!lengths[i]) continue;
            iov[niov].iov_base = const_cast<uint8_t*>(segments[i]);
            iov[niov++].iov_len = lengths[i];
        }
        alignas(struct cmsghdr) char ctl[CMSG_SPACE(sizeof(int))] {};
        struct msghdr msg {};
        msg.msg_iov = iov;
        msg.msg_iovlen = niov;
        if (pass_fd >= 0) {
            msg.msg_control = ctl;
            msg.msg_controllen = sizeof ctl;
            struct cmsghdr* cm = CMSG_FIRSTHDR(&msg);
            cm->cmsg_level = SOL_SOCKET;
            cm->cmsg_type = SCM_RIGHTS;
            cm->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(cm), &pass_fd, sizeof pass_fd);
        }
        for (;;) {
            if (!d.check(err)) return false;
            const ssize_t w = ::sendmsg(fd, &msg, MSG_NOSIGNAL | MSG_DONTWAIT);
            if (w < 0) {
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    if (!wait_io(fd, POLLOUT, d, err)) return false;
                    continue;
                }
                err = std::string("front link: sendmsg: ") + std::strerror(errno);
                return false;
            }
            if (w == 0) { err = "front link: sendmsg made no progress"; return false; }
            sent = (size_t) w;
            break;
        }
    }
    for (size_t i = 0; i < 4; ++i) {
        if (sent >= lengths[i]) { sent -= lengths[i]; continue; }
        if (!write_rest(fd, segments[i] + sent, lengths[i] - sent, d, err)) return false;
        sent = 0;
    }
    return d.check(err);
}

bool send_reply(int fd, uint64_t seq, bool ok, const std::string& text, std::string& err, uint32_t features = 0) {
    return send_frame_raw(fd, Op::Reply, seq, ok ? 0 : 1, ok ? features : 0, 0,
                          reinterpret_cast<const uint8_t*>(text.data()), text.size(), -1, -1, err);
}

} // namespace

bool LinkIdentity::valid(std::string& why) const {
    if (model_fingerprint == 0) { why = "model files could not be identified"; return false; }
    if (n_layers <= 1 || n_layers > 4096) { why = "bad layer count"; return false; }
    if (front_end <= 0 || front_end >= n_layers) { why = "the front stage must hold some but not all layers"; return false; }
    if (hc <= 0 || hc > 64 || n_embd <= 0 || n_embd > (1 << 20)) { why = "bad model geometry"; return false; }
    if (max_rows <= 0 || max_rows > (1 << 20)) { why = "bad hand-off row count"; return false; }
    if (max_context <= 0) { why = "bad context size"; return false; }
    return true;
}

bool send_frame(int fd, const Frame& f, int pass_fd, int timeout_ms, std::string& err) {
    return send_frame_raw(fd, f.op, f.seq, f.a, f.b, f.c, f.payload.data(), f.payload.size(), pass_fd, timeout_ms, err);
}

namespace {
bool is_token_op(Op op) {
    return op == Op::Run || op == Op::PlRun || op == Op::Prefill || op == Op::PfStart || op == Op::PfSync || op == Op::PfWaitStart;
}

bool valid_token_range(int64_t n, int64_t pos, int64_t limit, size_t bytes) {
    // Bound before multiplying or adding; signed wire fields may be malformed.
    return n > 0 && pos >= 0 && pos <= limit && n <= limit - pos &&
           uint64_t(n) <= kLinkMaxPayload / sizeof(int32_t) &&
           bytes == size_t(n) * sizeof(int32_t);
}

Recv recv_frame_impl(int fd, Frame& f, int* got_fd, int timeout_ms, std::string& err,
                     std::vector<int32_t>* tokens, size_t& payload_len) {
    struct ScopedFd {
        int fd=-1;
        ~ScopedFd(){if(fd>=0)(void)::close(fd);}
    } passed;
    uint8_t head[kHeader];
    const Deadline d(timeout_ms);
    bool eof = false;
    auto fail = [&]() {
        if (got_fd != nullptr) *got_fd = -1;
        return eof ? Recv::Eof : Recv::Error;
    };
    if (got_fd != nullptr) *got_fd=-1;
    if (!read_exact(fd, head, kHeader, d, &passed.fd, &eof, err)) return fail();
    const uint8_t* p = head;
    const uint32_t magic = get<uint32_t>(p);
    const uint16_t op = get<uint16_t>(p);
    const uint16_t reserved0=get<uint16_t>(p);
    f.seq = get<uint64_t>(p);
    f.a = get<int64_t>(p);
    f.b = get<int64_t>(p);
    f.c = get<int64_t>(p);
    const uint32_t len = get<uint32_t>(p);
    const uint32_t reserved1=get<uint32_t>(p);
    if (reserved0 || reserved1) { err="front link: nonzero reserved header fields"; return fail(); }
    if (magic != kLinkMagic) { err = "front link: not a front-link frame"; return fail(); }
    if (len > kLinkMaxPayload) { err = "front link: payload too large"; return fail(); }
    if (got_fd == nullptr && passed.fd >= 0) { err="front link: unexpected descriptor"; return fail(); }
    f.op = (Op) op;
    payload_len = len;
    // Receive token RPCs straight into aligned, live int32 objects. Reuse the
    // high-water allocation across prompt and decode RPCs; never read unused
    // elements. Non-token/malformed payloads keep the original byte path.
    try {
        if (tokens != nullptr && is_token_op(f.op) && len % sizeof(int32_t) == 0) {
            const size_t n = len / sizeof(int32_t);
            if (tokens->size() < n) tokens->resize(n);
            f.payload.clear();
            if (len > 0 && !read_exact(fd, reinterpret_cast<uint8_t*>(tokens->data()), len, d, nullptr, nullptr, err))
                return fail();
        } else {
            f.payload.resize(len);
            if (len > 0 && !read_exact(fd, f.payload.data(), len, d, nullptr, nullptr, err)) return fail();
        }
    } catch (const std::bad_alloc&) {
        err="front link: payload allocation failed"; return fail();
    } catch (const std::length_error&) {
        err="front link: payload allocation too large"; return fail();
    }
    if (got_fd != nullptr) *got_fd = std::exchange(passed.fd,-1);
    return Recv::Ok;
}
} // namespace

Recv recv_frame(int fd, Frame& f, int* got_fd, int timeout_ms, std::string& err) {
    size_t bytes = 0;
    return recv_frame_impl(fd, f, got_fd, timeout_ms, err, nullptr, bytes);
}

namespace {

// The hello's payload -> identity and the mapped region.  Takes ownership of `got` (the passed descriptor).
bool parse_hello(const Frame& f, int got, LinkIdentity& id, SharedRegion& region, std::string& why) {
    auto drop = [&](const char* w) {
        if (got >= 0) (void) ::close(got);
        why = w;
        return false;
    };
    const uint8_t* p = f.payload.data();
    constexpr size_t fixed = 4 + 4 + 8 + 4 * 6 + 8 + 8;
    if (f.payload.size() < fixed) return drop("short hello");
    id.protocol = get<uint32_t>(p);
    id.features = get<uint32_t>(p) & kLinkFeatures;
    id.model_fingerprint = get<uint64_t>(p);
    id.n_layers = get<int32_t>(p);
    id.front_end = get<int32_t>(p);
    id.hc = get<int32_t>(p);
    id.n_embd = get<int32_t>(p);
    id.max_rows = get<int32_t>(p);
    (void) get<int32_t>(p);
    id.max_context = get<int64_t>(p);
    const uint64_t n_slots = get<uint64_t>(p);
    std::vector<size_t> sizes;
    if (n_slots == 0 || n_slots > SharedRegion::kMaxSlots || f.payload.size() != fixed + n_slots * 8)
        return drop("bad hello slot table");
    for (uint64_t i = 0; i < n_slots; ++i) sizes.push_back((size_t) get<uint64_t>(p));
    if (id.protocol != kLinkProtocol) return drop("protocol version mismatch");
    std::string e;
    if (!id.valid(e)) { if (got >= 0) (void) ::close(got); why = "identity: " + e; return false; }
    if (got < 0) { why = "the hello carries no hand-off memory"; return false; }
    return SharedRegion::adopt(got, sizes, region, why);   // adopt owns `got` from here
}

/// Incremental parser for the existing v5 wire. Only the current wire frame,
/// one header/span, and the final typed vectors are resident. Validate the
/// complete layout before allocating any embedding storage.
struct ImageInput {
    FrontImages value;
    size_t total = 0, consumed = 0, n_img = 0, n_pos = 0, n_rows = 0;
    size_t pos_bytes = 0, row_bytes = 0;
    uint8_t scratch[kImagesHeader]{};
    size_t have = 0;
    int64_t end = 0;
    uint64_t rows = 0;
    bool header = false, spans_done = false;

    bool take(const uint8_t*& p, size_t& n, size_t want) {
        const size_t k = std::min(n, want - have);
        if (k) std::memcpy(scratch + have, p, k);
        have += k;
        p += k;
        n -= k;
        return have == want;
    }

    bool append(int64_t advertised_total, int64_t off, const uint8_t* p, size_t n,
                const LinkIdentity& id, std::string& why) {
        if (off == 0) {
            *this = {};
            if (advertised_total < (int64_t) kImagesHeader ||
                uint64_t(advertised_total) > SIZE_MAX) {
                why = "bad image input piece"; return false;
            }
            total = size_t(advertised_total);
        }
        if (advertised_total < 0 || uint64_t(advertised_total) != total || off < 0 ||
            uint64_t(off) != consumed || n == 0 || n > total - consumed) {
            why = "bad image input piece"; return false;
        }
        consumed += n;
        if (!header) {
            if (!take(p, n, kImagesHeader)) return true;
            const uint8_t* q = scratch;
            if (get<uint32_t>(q) != kImagesMagic) { why = "not an image input"; return false; }
            (void) get<uint32_t>(q);
            const int64_t len = get<int64_t>(q);
            const uint64_t ni = get<uint64_t>(q), np = get<uint64_t>(q), nr = get<uint64_t>(q);
            if (len < 1 || len > id.max_context || id.n_embd <= 0) {
                why = "image input: bad prompt length"; return false;
            }
            // Bound using division and subtracting from the advertised size:
            // no count multiplication (including max_context*n_embd) can wrap.
            auto count_fits = [](uint64_t count, uint64_t max, uint64_t mul) {
                return max > UINT64_MAX / mul || count <= max * mul;
            };
            if (ni > uint64_t(len) || !count_fits(np, uint64_t(id.max_context) + 4096, 3) ||
                np % 3 != 0 || !count_fits(nr, uint64_t(len), uint64_t(id.n_embd))) {
                why = "image input: bad counts"; return false;
            }
            size_t left = total - kImagesHeader;
            auto consume = [&](uint64_t count, size_t width) {
                if (count > left / width) return false;
                left -= size_t(count) * width;
                return true;
            };
            if (!consume(ni, 24) || !consume(np, sizeof(int32_t)) ||
                !consume(nr, sizeof(float)) || left != 0) {
                why = "image input: bad size"; return false;
            }
            if ((ni == 0) != (np == 0)) {
                why = "image input: a position table goes with images and only with them"; return false;
            }
            value.n = len;
            n_img = size_t(ni); n_pos = size_t(np); n_rows = size_t(nr);
            // No allocation from unreceived span counts. Build spans as they
            // arrive, so a rejected first span never reserves a huge table.
            header = true;
            have = 0;
        }
        while (value.images.size() < n_img) {
            if (!take(p, n, 24)) return true;
            const uint8_t* q = scratch;
            ImageSpan span;
            span.start = get<int64_t>(q);
            span.hash = get<uint64_t>(q);
            span.rows = get<int64_t>(q);
            if (span.start < end || span.rows < 1 || span.rows > value.n - span.start) {
                why = "image input: images outside the prompt or out of order"; return false;
            }
            end = span.start + span.rows;
            rows += uint64_t(span.rows);
            value.images.push_back(span);
            have = 0;
        }
        if (!spans_done) {
            if (n_rows % size_t(id.n_embd) != 0 || rows != n_rows / size_t(id.n_embd)) {
                why = "image input: the rows do not match the images"; return false;
            }
            spans_done = true;
        }
        auto copy = [&](auto& v, size_t count, size_t& offset) {
            constexpr size_t width = sizeof(typename std::decay_t<decltype(v)>::value_type);
            const size_t k = std::min(n, count * width - offset);
            if (k) {
                // Reserve once but construct only received cells. In
                // particular, a truncated row stream never zero-touches its
                // claimed (potentially multi-GiB) full embedding allocation.
                if (v.capacity() < count) v.reserve(count);
                const size_t used = offset + k;
                v.resize(used / width + (used % width != 0));
                std::memcpy(reinterpret_cast<uint8_t*>(v.data()) + offset, p, k);
            }
            offset += k; p += k; n -= k;
        };
        copy(value.mrope, n_pos, pos_bytes);
        copy(value.rows, n_rows, row_bytes);
        if (n != 0) { why = "image input: bad size"; return false; }
        return true;
    }

    bool complete() const {
        return total != 0 && consumed == total && spans_done &&
               pos_bytes == n_pos * sizeof(int32_t) && row_bytes == n_rows * sizeof(float);
    }
};

int serve_loop(int fd, FrontBackend& backend, std::string& err, bool greeted, LinkIdentity id) {
    int window = 0;   // the rows of the window that waits for its commit
    int pl_t[2] = {0, 0};   // the rows of each parity's last pipelined window (0: none since the last other operation)
    ImageInput images;   // typed, incremental image input received so far (Op::Images)
    int pf_pending = -1;           // the prompt row buffer of the chunk read ahead and not waited for (-1: none)
    Frame f;
    std::vector<int32_t> tok;      // reused across Run/PlRun/Prefill/PfStart to avoid per-RPC heap traffic
    for (;;) {
        int got = -1;
        size_t payload_len = 0;
        const Recv r = recv_frame_impl(fd, f, &got, -1, err, &tok, payload_len);
        if (r == Recv::Eof) return 0;   // the host closed the socket: a clean end
        if (r == Recv::Error) return 1;
        std::string e;
        auto fatal = [&](const std::string& why) {
            std::string ignored;
            (void) send_reply(fd, f.seq, false, why, ignored);
            err = "front link: " + why;
            return 1;
        };
        if (f.op != Op::Hello && got >= 0) {
            (void) ::close(got);
            return fatal("descriptor outside hello");
        }
        if (f.op != Op::Hello && f.op != Op::Images && !is_token_op(f.op) && payload_len != 0)
            return fatal("unexpected control payload");
        if (f.op == Op::Hello) {
            if (greeted) { if (got >= 0) (void) ::close(got); return fatal("a second hello"); }
            SharedRegion region;
            if (!parse_hello(f, got, id, region, e)) return fatal(e);
            if (!backend.attach(id, std::move(region), e)) return fatal("refused: " + e);
            greeted = true;
            if (!send_reply(fd, f.seq, true, "", err, id.features)) return 1;
            continue;
        }
        if (!greeted) return fatal("an operation before the hello");
        bool ok = false;
        if (f.op != Op::Images && images.total != 0) {
            // An interleaved request cannot resume an earlier partial image.
            images = {};
        }
        if (f.op != Op::PfStart && f.op != Op::PfWait && f.op != Op::PfSync && f.op != Op::PfWaitStart) pf_pending = -1;   // (the backend waits for the chunk first)
        switch (f.op) {
        case Op::Run: {
            const int64_t T = f.a, pos0 = f.b;
            if (T > id.max_rows || !valid_token_range(T, pos0, id.max_context, payload_len)) {
                e = "bad window";
                break;
            }
            if (window != 0) { e = "a window is still waiting for its commit"; break; }
            pl_t[0] = pl_t[1] = 0;
            ok = backend.run((int) T, tok.data(), pos0, e);
            if (ok) window = (int) T;
            break;
        }
        case Op::PlRun: {
            const int64_t T = f.a, pos0 = f.b, q = f.c;
            if (q < 0 || q > 1 || T > id.max_rows || !valid_token_range(T, pos0, id.max_context, payload_len)) {
                e = "bad pipelined window";
                break;
            }
            if (window != 0) { e = "a window is still waiting for its commit"; break; }
            pl_t[q] = 0;   // (a failed launch leaves nothing to commit or undo)
            ok = backend.pl_run((int) q, (int) T, tok.data(), pos0, e);
            if (ok) pl_t[q] = (int) T;
            break;
        }
        case Op::PlCommit: {
            const int64_t n = f.a, q = f.c;
            if (q < 0 || q > 1) { e = "bad window parity"; break; }
            if (pl_t[q] == 0) { e = "no pipelined window of that parity to commit"; break; }
            if (n < 1 || n > pl_t[q]) { e = "bad commit length"; break; }
            ok = backend.pl_commit((int) q, (int) n, e);   // (the window stays: an undo may replay its commit)
            break;
        }
        case Op::PlUndo: {
            const int64_t q = f.c;
            if (q < 0 || q > 1) { e = "bad window parity"; break; }
            if (pl_t[q] == 0) { e = "no pipelined window of that parity to undo"; break; }
            ok = backend.pl_undo((int) q, e);
            break;
        }
        case Op::Commit: {
            if (window == 0) { e = "no window to commit"; break; }
            if (f.a < 1 || f.a > window) { e = "bad commit length"; break; }
            ok = backend.commit((int) f.a, e);
            window = 0;   // a failed commit leaves no window either: the host resets the session before it goes on
            break;
        }
        case Op::Prefill: {
            const int64_t n = f.a, pos0 = f.b;
            if (!valid_token_range(n, pos0, id.max_context, payload_len)) {
                e = "bad prompt chunk";
                break;
            }
            if (window != 0) { e = "a window is still waiting for its commit"; break; }
            pl_t[0] = pl_t[1] = 0;
            ok = backend.prefill(tok.data(), n, pos0, f.c != 0, e);
            break;
        }
        case Op::PfStart:
        case Op::PfSync: {
            const int64_t n = f.a, pos0 = f.b, buf = f.c;
            if (!valid_token_range(n, pos0, id.max_context, payload_len) || buf < 0 || buf > 1) {
                e = "bad prompt chunk";
                break;
            }
            if (window != 0) { e = "a window is still waiting for its commit"; break; }
            if (pf_pending >= 0) { e = "a prompt chunk is still in flight"; break; }
            pl_t[0] = pl_t[1] = 0;
            ok = backend.prefill_start(tok.data(), n, pos0, (int) buf, e);
            if (ok) {
                if (f.op == Op::PfSync) {
                    // Same worker start/settle and same shared slot as two
                    // separate calls, no early successful reply.
                    ok = backend.prefill_wait((int) buf, e);
                } else {
                    pf_pending = (int) buf;
                }
            }
            break;
        }
        case Op::PfWaitStart: {
            const int64_t n = f.a, pos0 = f.b, buf = f.c;
            if (!(id.features & kLinkPfWaitStart)) return fatal("prompt wait/start was not negotiated");
            if (!valid_token_range(n, pos0, id.max_context, payload_len) || buf < 0 || buf > 1 ||
                window != 0 || pf_pending != buf) {
                e = "bad prompt wait/start"; break;
            }
            pf_pending = -1;
            // Do not launch the next chunk until the previous fence has
            // passed; failure leaves no next chunk in flight.
            if (!backend.prefill_wait((int)buf, e)) break;
            ok = backend.prefill_start(tok.data(), n, pos0, 1 - (int)buf, e);
            if (ok) pf_pending = 1 - (int)buf;
            break;
        }
        case Op::PfWait: {
            if (f.c < 0 || f.c > 1 || pf_pending != (int) f.c) { e = "no prompt chunk in flight in that buffer"; pf_pending = -1; break; }
            pf_pending = -1;
            ok = backend.prefill_wait((int) f.c, e);
            break;
        }
        case Op::Session: {
            if (f.a < (int64_t) SessionOp::Reset || f.a > (int64_t) kLastSessionOp) { e = "bad session operation"; break; }
            if (ends_window((SessionOp) f.a)) pl_t[0] = pl_t[1] = 0;
            ok = backend.session((SessionOp) f.a, f.b, f.c, e);
            if (ok && ends_window((SessionOp) f.a)) window = 0;   // a session operation ends a window not committed (not Drop)
            break;
        }
        case Op::Images: {   // one piece of a request's image input; the last one hands the whole to the backend
            if (window != 0) {
                images = {};
                std::vector<uint8_t>().swap(f.payload);
                e = "a window is still waiting for its commit";
                break;
            }
            pl_t[0] = pl_t[1] = 0;
            try {
                ok = images.append(f.a, f.b, f.payload.data(), f.payload.size(), id, e);
                if (ok && images.complete()) {
                    ok = backend.images(images.value, e);
                    images = {};
                }
            } catch (const std::bad_alloc&) {
                ok = false; e = "image input: allocation failed";
            } catch (const std::length_error&) {
                ok = false; e = "image input: allocation too large";
            }
            if (!ok) images = {};
            if (images.total == 0) std::vector<uint8_t>().swap(f.payload);
            break;
        }
        case Op::Shutdown:
            if (!send_reply(fd, f.seq, true, "", err)) return 1;
            return 0;
        default:
            return fatal("unknown operation");
        }
        if (!ok && e.empty()) e = "the front stage failed without a message";
        if (!send_reply(fd, f.seq, ok, ok ? "" : e, err)) return 1;
    }
}

} // namespace

int serve_front(int fd, FrontBackend& backend, std::string& err) { return serve_loop(fd, backend, err, false, LinkIdentity{}); }

int serve_front_greeted(int fd, FrontBackend& backend, const LinkIdentity& id, std::string& err) {
    return serve_loop(fd, backend, err, true, id);
}

Recv front_accept(int fd, LinkIdentity& id, SharedRegion& region, uint64_t& seq, std::string& err) {
    Frame f;
    int got = -1;
    const Recv r = recv_frame(fd, f, &got, -1, err);
    if (r != Recv::Ok) return r;
    seq = f.seq;
    std::string why;
    if (f.op != Op::Hello) {
        if (got >= 0) (void) ::close(got);
        why = "an operation before the hello";
    } else if (parse_hello(f, got, id, region, why)) {
        return Recv::Ok;
    }
    std::string ignored;
    (void) send_reply(fd, f.seq, false, why, ignored);
    err = "front link: " + why;
    return Recv::Error;
}

bool front_accept_reply(int fd, uint64_t seq, bool ok, const std::string& why, std::string& err, uint32_t features) {
    return send_reply(fd, seq, ok, ok ? "" : "refused: " + why, err, features & kLinkFeatures);
}

uint64_t model_fingerprint(const std::string& pack_dir, const std::vector<std::string>& files,
                           std::string_view model_config) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    };
    auto number = [&](uint64_t v) { mix(&v, sizeof v); };
    const auto meta = [&](const struct stat& st) {
        number((uint64_t)st.st_dev);
        number((uint64_t)st.st_ino);
        number((uint64_t)st.st_size);
        number((uint64_t)st.st_mtim.tv_sec);
        number((uint64_t)st.st_mtim.tv_nsec);
    };
    const auto path_meta = [&](const std::string& p, bool optional) {
        struct stat st {};
        if (::stat(p.c_str(), &st) != 0) {
            if (!optional || errno != ENOENT) return false;
            number(0);
            return true;
        }
        if (!S_ISREG(st.st_mode) || st.st_size < 0) return false;
        number(1);
        meta(st);
        return true;
    };

    if (pack_dir.empty() && files.empty()) return 0;
    number(model_config.size());
    mix(model_config.data(), model_config.size());
    number(!pack_dir.empty());
    if (!pack_dir.empty()) {
        const int fd = ::open((pack_dir + "/index.txt").c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        if (fd < 0) return 0;
        struct stat st {};
        if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
            (void)::close(fd);
            return 0;
        }
        meta(st);
        std::FILE* f = ::fdopen(fd, "rb");
        if (!f) { (void)::close(fd); return 0; }
        char buf[65536];
        for (size_t n; (n = std::fread(buf, 1, sizeof buf, f)) > 0;) mix(buf, n);
        const bool ok = std::ferror(f) == 0;
        std::fclose(f);
        if (!ok) return 0;
        // Native runs can omit pack payloads entirely. Where present, an
        // alternate dense/expert payload with the same index is not a match.
        for (const char* name : {"dense.bin", "embd.bin", "experts.bin", "extra.bin", "native_experts.txt"})
            if (!path_meta(pack_dir + "/" + name, true)) return 0;
    }
    number(files.size());
    for (const std::string& path : files)
        if (!path_meta(path, false)) return 0;
    return h == 0 ? 1 : h;
}

namespace {
// The serialized prefix is independent of the large already-contiguous
// position table and embedding rows. Both the public encoder and streaming
// sender use the very same byte layout.
size_t images_prefix_size(const FrontImages& im) {
    return kImagesHeader + im.images.size() * 24;
}

void write_images_prefix(uint8_t* p, const FrontImages& im, size_t positions) {
    put<uint32_t>(p, kImagesMagic);
    put<uint32_t>(p, 0);
    put<int64_t>(p, im.n);
    put<uint64_t>(p, (uint64_t) im.images.size());
    put<uint64_t>(p, (uint64_t) positions);
    put<uint64_t>(p, (uint64_t) im.rows.size());
    for (const ImageSpan& s : im.images) {
        put<int64_t>(p, s.start);
        put<uint64_t>(p, s.hash);
        put<int64_t>(p, s.rows);
    }
}
} // namespace

std::vector<uint8_t> encode_images(const FrontImages& im) {
    const size_t prefix = images_prefix_size(im);
    std::vector<uint8_t> out(prefix + im.mrope.size() * sizeof(int32_t) +
                            im.rows.size() * sizeof(float));
    write_images_prefix(out.data(), im, im.mrope.size());
    uint8_t* p = out.data() + prefix;
    if (!im.mrope.empty()) { std::memcpy(p, im.mrope.data(), im.mrope.size() * sizeof(int32_t)); p += im.mrope.size() * sizeof(int32_t); }
    if (!im.rows.empty()) std::memcpy(p, im.rows.data(), im.rows.size() * sizeof(float));
    return out;
}

bool decode_images(const std::vector<uint8_t>& bytes, const LinkIdentity& id, FrontImages& im, std::string& why) {
    if (bytes.size() < kImagesHeader) { why = "short image input"; return false; }
    if (bytes.size() > size_t(INT64_MAX)) { why = "image input: bad size"; return false; }
    ImageInput input;
    try {
        if (!input.append((int64_t) bytes.size(), 0, bytes.data(), bytes.size(), id, why)) return false;
        if (!input.complete()) { why = "image input: bad size"; return false; }
        im = std::move(input.value);
        return true;
    } catch (const std::bad_alloc&) {
        why = "image input: allocation failed"; return false;
    } catch (const std::length_error&) {
        why = "image input: allocation too large"; return false;
    }
}

bool RemoteFrontStage::call_raw(Op op, int64_t a, int64_t b, int64_t c,
                                const void* payload, size_t payload_len, int pass_fd, std::string& err,
                                const void* payload2, size_t len2, const void* payload3, size_t len3) {
    if (broken_) { err = broken_why_; return false; }
    auto broke = [&](const std::string& why) {
        broken_ = true;
        broken_why_ = why;
        err = why;
        return false;
    };
    const uint64_t seq = ++seq_;
    std::string e;
    if (!send_frame_raw(fd_, op, seq, a, b, c, static_cast<const uint8_t*>(payload), payload_len,
                        pass_fd, timeout_ms_, e, static_cast<const uint8_t*>(payload2), len2,
                        static_cast<const uint8_t*>(payload3), len3)) {
        return broke(e);
    }
    const Recv r = recv_frame(fd_, reply_, nullptr, timeout_ms_, e);
    if (r == Recv::Eof) return broke("front link: the front stage worker closed the socket");
    if (r == Recv::Error) return broke(e);
    if (reply_.op != Op::Reply || reply_.seq != seq) return broke("front link: a reply out of order");
    if ((reply_.a!=0 && reply_.a!=1) || (reply_.b!=0 && (op!=Op::Hello || reply_.a!=0)) || reply_.c!=0 ||
        (reply_.a==0 && !reply_.payload.empty())) return broke("front link: invalid reply fields");
    if (reply_.a != 0) {
        err.assign(reply_.payload.begin(), reply_.payload.end());
        if (err.empty()) err = "the front stage failed without a message";
        return false;
    }
    return true;
}

bool RemoteFrontStage::call(Frame& req, int pass_fd, std::string& err) {
    const bool ok = call_raw(req.op, req.a, req.b, req.c, req.payload.data(), req.payload.size(), pass_fd, err);
    req.seq = seq_;
    return ok;
}

bool RemoteFrontStage::hello(const LinkIdentity& id, const SharedRegion& region, std::string& err) {
    if (greeted_) { err = "front link: a second hello"; return false; }
    std::string why;
    if (!id.valid(why)) { err = "front link: identity: " + why; return false; }
    if (!region.valid()) { err = "front link: no hand-off memory"; return false; }
    Frame f;
    f.op = Op::Hello;
    const size_t n = region.slots();
    f.payload.resize(4 + 4 + 8 + 4 * 6 + 8 + 8 + n * 8);
    uint8_t* p = f.payload.data();
    put<uint32_t>(p, id.protocol);
    put<uint32_t>(p, id.features);
    put<uint64_t>(p, id.model_fingerprint);
    put<int32_t>(p, id.n_layers);
    put<int32_t>(p, id.front_end);
    put<int32_t>(p, id.hc);
    put<int32_t>(p, id.n_embd);
    put<int32_t>(p, id.max_rows);
    put<int32_t>(p, 0);
    put<int64_t>(p, id.max_context);
    put<uint64_t>(p, (uint64_t) n);
    for (size_t i = 0; i < n; ++i) put<uint64_t>(p, (uint64_t) region.slot_bytes(i));
    if (!call(f, region.descriptor(), err)) {
        if (!broken_) { broken_ = true; broken_why_ = "front link: the front stage refused the hello: " + err; err = broken_why_; }
        return false;
    }
    if (reply_.b != id.features || (id.features & ~kLinkFeatures)) {
        broken_ = true;
        broken_why_ = (uint64_t(reply_.b) & ~uint64_t(id.features))
            ? "front link: invalid reply fields"
            : "front link: requested features were not negotiated";
        err = broken_why_;
        return false;
    }
    features_ = id.features;
    greeted_ = true;
    return true;
}

bool RemoteFrontStage::run(int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    if (T < 1 || tokens == nullptr) { err = "front link: bad window"; return false; }
    return call_raw(Op::Run, T, pos0, 0, tokens, (size_t) T * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::commit(int n_keep, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    return call_raw(Op::Commit, n_keep, 0, 0, nullptr, 0, -1, err);
}

bool RemoteFrontStage::prefill(const int32_t* tokens, int64_t n, int64_t pos0, bool last, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    if (n < 1 || tokens == nullptr || uint64_t(n) > kLinkMaxPayload / sizeof(int32_t)) {
        err = "front link: bad prompt chunk";
        return false;
    }
    return call_raw(Op::Prefill, n, pos0, last ? 1 : 0, tokens, (size_t) n * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::session(SessionOp op, int64_t a, int64_t b, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    return call_raw(Op::Session, (int64_t) op, a, b, nullptr, 0, -1, err);
}

bool RemoteFrontStage::images(FrontImages& im, std::string& err) {
    return images_with_positions(im, im.mrope, err);
}

bool RemoteFrontStage::images_with_positions(const FrontImages& im, const std::vector<int32_t>& positions, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    // Send the prefix and typed position/row data without a copy even when
    // they share one frame. The old chunk boundaries and RPC count remain.
    const size_t prefix_size = images_prefix_size(im);
    const size_t pos_bytes = positions.size() * sizeof(int32_t);
    const size_t row_bytes = im.rows.size() * sizeof(float);
    if (prefix_size > size_t(INT64_MAX) || pos_bytes > size_t(INT64_MAX) - prefix_size ||
        row_bytes > size_t(INT64_MAX) - prefix_size - pos_bytes) {
        err = "front link: image input too large";
        return false;
    }
    const size_t total = prefix_size + pos_bytes + row_bytes;
    std::vector<uint8_t> prefix(prefix_size);
    write_images_prefix(prefix.data(), im, positions.size());
    const uint8_t* segs[] = {prefix.data(), reinterpret_cast<const uint8_t*>(positions.data()),
                            reinterpret_cast<const uint8_t*>(im.rows.data())};
    const size_t sizes[] = {prefix.size(), pos_bytes, row_bytes};
    size_t seg = 0, within = 0;
    for (size_t off = 0; off < total;) {
        const size_t len = std::min(kLinkMaxPayload, total - off);
        const uint8_t* pieces[3] = {};
        size_t lengths[3] = {}, nparts = 0, done = 0;
        while (done < len) {
            while (within == sizes[seg]) { ++seg; within = 0; }
            const size_t take = std::min(len - done, sizes[seg] - within);
            pieces[nparts] = segs[seg] + within;
            lengths[nparts++] = take;
            within += take;
            done += take;
        }
        if (!call_raw(Op::Images, (int64_t)total, (int64_t)off, 0,
                      pieces[0], lengths[0], -1, err, pieces[1], lengths[1], pieces[2], lengths[2])) return false;
        off += len;
    }
    return true;
}

bool RemoteFrontStage::pl_run(int parity, int T, const int32_t* tokens, int64_t pos0, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    if (T < 1 || tokens == nullptr || parity < 0 || parity > 1) { err = "front link: bad pipelined window"; return false; }
    return call_raw(Op::PlRun, T, pos0, parity, tokens, (size_t) T * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::pl_commit(int parity, int n_keep, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    return call_raw(Op::PlCommit, n_keep, 0, parity, nullptr, 0, -1, err);
}

bool RemoteFrontStage::pl_undo(int parity, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    return call_raw(Op::PlUndo, 0, 0, parity, nullptr, 0, -1, err);
}

bool RemoteFrontStage::prefill_start(const int32_t* tokens, int64_t n, int64_t pos0, int buf, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    if (n < 1 || tokens == nullptr || buf < 0 || buf > 1 || uint64_t(n) > kLinkMaxPayload / sizeof(int32_t)) {
        err = "front link: bad prompt chunk";
        return false;
    }
    return call_raw(Op::PfStart, n, pos0, buf, tokens, (size_t) n * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::prefill_wait_start(const int32_t* tokens, int64_t n, int64_t pos0, int buf, std::string& err) {
    if (!greeted_ || !(features_ & kLinkPfWaitStart)) {
        err = "front link: prompt wait/start was not negotiated"; return false;
    }
    if (n < 1 || tokens == nullptr || buf < 0 || buf > 1 || uint64_t(n) > kLinkMaxPayload / sizeof(int32_t)) {
        err = "front link: bad prompt wait/start"; return false;
    }
    return call_raw(Op::PfWaitStart, n, pos0, buf, tokens, (size_t)n * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::prefill_sync_slot(const int32_t* tokens, int64_t n, int64_t pos0, int buf, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    if (n < 1 || tokens == nullptr || buf < 0 || buf > 1 || uint64_t(n) > kLinkMaxPayload / sizeof(int32_t)) {
        err = "front link: bad prompt chunk";
        return false;
    }
    return call_raw(Op::PfSync, n, pos0, buf, tokens, (size_t) n * sizeof(int32_t), -1, err);
}

bool RemoteFrontStage::prefill_wait(int buf, std::string& err) {
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    return call_raw(Op::PfWait, 0, 0, buf, nullptr, 0, -1, err);
}

bool RemoteFrontStage::shutdown(std::string& err) {
    const bool ok = call_raw(Op::Shutdown, 0, 0, 0, nullptr, 0, -1, err);
    if (!broken_) { broken_ = true; broken_why_ = "front link: closed by shutdown"; }
    return ok;
}

} // namespace strata::mixed_split
