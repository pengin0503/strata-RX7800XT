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
    bool bounded;
    Clock::time_point at;
    explicit Deadline(int timeout_ms)
        : bounded(timeout_ms >= 0), at(Clock::now() + std::chrono::milliseconds(timeout_ms < 0 ? 0 : timeout_ms)) {}
    /// poll()'s timeout argument: what is left, -1 without a limit
    int left() const {
        if (!bounded) return -1;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(at - Clock::now()).count();
        return ms <= 0 ? 0 : (int) ms;
    }
};

bool wait_io(int fd, short events, const Deadline& d, std::string& err) {
    for (;;) {
        struct pollfd p {};
        p.fd = fd;
        p.events = events;
        const int rc = ::poll(&p, 1, d.left());
        if (rc > 0) return true;   // readable/writable, or hung up: the read or write that follows reports it
        if (rc == 0) { err = "front link: timed out"; return false; }
        if (errno != EINTR) { err = std::string("front link: poll: ") + std::strerror(errno); return false; }
    }
}

template <typename T> void put(uint8_t*& p, T v) { std::memcpy(p, &v, sizeof v); p += sizeof v; }
template <typename T> T get(const uint8_t*& p) { T v; std::memcpy(&v, p, sizeof v); p += sizeof v; return v; }

bool write_rest(int fd, const uint8_t* p, size_t n, const Deadline& d, std::string& err) {
    while (n > 0) {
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
    return true;
}

/// Reads exactly `n` bytes.  `eof_at_start` (may be null) is set when the peer closed before the first byte.
bool read_exact(int fd, uint8_t* p, size_t n, const Deadline& d, int* got_fd, bool* eof_at_start, std::string& err) {
    size_t have = 0;
    if (eof_at_start != nullptr) *eof_at_start = false;
    while (have < n) {
        struct iovec iov {};
        iov.iov_base = p + have;
        iov.iov_len = n - have;
        alignas(struct cmsghdr) char ctl[CMSG_SPACE(sizeof(int))];
        struct msghdr msg {};
        msg.msg_iov = &iov;
        msg.msg_iovlen = 1;
        if (got_fd != nullptr) { msg.msg_control = ctl; msg.msg_controllen = sizeof ctl; }
        // Only the frame header can carry a descriptor. The payload needs
        // neither the ancillary-buffer syscall nor control-message iteration.
        const ssize_t r = got_fd != nullptr
            ? ::recvmsg(fd, &msg, MSG_CMSG_CLOEXEC | MSG_DONTWAIT)
            : ::recv(fd, p + have, n - have, MSG_DONTWAIT);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                if (!wait_io(fd, POLLIN, d, err)) return false;
                continue;
            }
            err = std::string("front link: recv: ") + std::strerror(errno);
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
    return true;
}

bool send_frame_raw(int fd, Op op, uint64_t seq, int64_t a, int64_t b, int64_t c,
                    const uint8_t* payload, size_t payload_len, int pass_fd, int timeout_ms, std::string& err) {
    if (payload_len > kLinkMaxPayload) { err = "front link: payload too large"; return false; }
    uint8_t head[kHeader];
    uint8_t* p = head;
    put<uint32_t>(p, kLinkMagic);
    put<uint16_t>(p, (uint16_t) op);
    put<uint16_t>(p, 0);
    put<uint64_t>(p, seq);
    put<int64_t>(p, a);
    put<int64_t>(p, b);
    put<int64_t>(p, c);
    put<uint32_t>(p, (uint32_t) payload_len);
    put<uint32_t>(p, 0);
    const Deadline d(timeout_ms);
    size_t sent = 0;
    if (pass_fd >= 0 || payload_len > 0) {
        // Run/Prefill/Images carry both a header and raw payload. Offer them in one
        // nonblocking zero-copy scatter/gather syscall; a descriptor rides the first bytes.
        struct iovec iov[2] {};
        iov[0].iov_base = head;
        iov[0].iov_len = kHeader;
        iov[1].iov_base = const_cast<uint8_t*>(payload);   // sendmsg does not modify its input
        iov[1].iov_len = payload_len;
        alignas(struct cmsghdr) char ctl[CMSG_SPACE(sizeof(int))] {};
        struct msghdr msg {};
        msg.msg_iov = iov;
        msg.msg_iovlen = payload_len == 0 ? 1 : 2;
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
    if (sent < kHeader && !write_rest(fd, head + sent, kHeader - sent, d, err)) return false;
    const size_t payload_sent = sent > kHeader ? sent - kHeader : 0;
    return payload_sent == payload_len ||
           write_rest(fd, payload + payload_sent, payload_len - payload_sent, d, err);
}

bool send_reply(int fd, uint64_t seq, bool ok, const std::string& text, std::string& err) {
    return send_frame_raw(fd, Op::Reply, seq, ok ? 0 : 1, 0, 0,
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
    return op == Op::Run || op == Op::PlRun || op == Op::Prefill || op == Op::PfStart;
}

bool valid_token_range(int64_t n, int64_t pos, int64_t limit, size_t bytes) {
    // Bound before multiplying or adding; signed wire fields may be malformed.
    return n > 0 && pos >= 0 && pos <= limit && n <= limit - pos &&
           uint64_t(n) <= kLinkMaxPayload / sizeof(int32_t) &&
           bytes == size_t(n) * sizeof(int32_t);
}

Recv recv_frame_impl(int fd, Frame& f, int* got_fd, int timeout_ms, std::string& err,
                     std::vector<int32_t>* tokens, size_t& payload_len) {
    int passed = -1;
    uint8_t head[kHeader];
    const Deadline d(timeout_ms);
    bool eof = false;
    auto fail = [&]() {
        if (passed >= 0) (void) ::close(passed);
        if (got_fd != nullptr) *got_fd = -1;
        return eof ? Recv::Eof : Recv::Error;
    };
    if (!read_exact(fd, head, kHeader, d, &passed, &eof, err)) return fail();
    const uint8_t* p = head;
    const uint32_t magic = get<uint32_t>(p);
    const uint16_t op = get<uint16_t>(p);
    (void) get<uint16_t>(p);
    f.seq = get<uint64_t>(p);
    f.a = get<int64_t>(p);
    f.b = get<int64_t>(p);
    f.c = get<int64_t>(p);
    const uint32_t len = get<uint32_t>(p);
    if (magic != kLinkMagic) { err = "front link: not a front-link frame"; return fail(); }
    if (len > kLinkMaxPayload) { err = "front link: payload too large"; return fail(); }
    f.op = (Op) op;
    payload_len = len;
    // Receive token RPCs straight into aligned, live int32 objects. Reuse the
    // high-water allocation across prompt and decode RPCs; never read unused
    // elements. Non-token/malformed payloads keep the original byte path.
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
    if (got_fd != nullptr) *got_fd = passed;
    else if (passed >= 0) (void) ::close(passed);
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
    (void) get<uint32_t>(p);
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

int serve_loop(int fd, FrontBackend& backend, std::string& err, bool greeted, LinkIdentity id) {
    int window = 0;   // the rows of the window that waits for its commit
    int pl_t[2] = {0, 0};   // the rows of each parity's last pipelined window (0: none since the last other operation)
    std::vector<uint8_t> images;   // the image input received so far (Op::Images)
    int pf_pending = -1;           // the prompt row buffer of the chunk read ahead and not waited for (-1: none)
    Frame f;
    std::vector<int32_t> tok;      // reused across Run/PlRun/Prefill/PfStart to avoid per-RPC heap traffic
    for (;;) {
        int got = -1;
        size_t payload_len = 0;
        const Recv r = recv_frame_impl(fd, f, &got, -1, err, &tok, payload_len);
        if (r == Recv::Eof) return 0;   // the host closed the socket: a clean end
        if (r == Recv::Error) return 1;
        if (f.op != Op::Hello && got >= 0) { (void) ::close(got); got = -1; }
        std::string e;
        auto fatal = [&](const std::string& why) {
            std::string ignored;
            (void) send_reply(fd, f.seq, false, why, ignored);
            err = "front link: " + why;
            return 1;
        };
        if (f.op == Op::Hello) {
            if (greeted) { if (got >= 0) (void) ::close(got); return fatal("a second hello"); }
            SharedRegion region;
            if (!parse_hello(f, got, id, region, e)) return fatal(e);
            if (!backend.attach(id, std::move(region), e)) return fatal("refused: " + e);
            greeted = true;
            if (!send_reply(fd, f.seq, true, "", err)) return 1;
            continue;
        }
        if (!greeted) return fatal("an operation before the hello");
        bool ok = false;
        if (f.op != Op::PfStart && f.op != Op::PfWait) pf_pending = -1;   // (the backend waits for the chunk first)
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
        case Op::PfStart: {
            const int64_t n = f.a, pos0 = f.b, buf = f.c;
            if (!valid_token_range(n, pos0, id.max_context, payload_len) || buf < 0 || buf > 1) {
                e = "bad prompt chunk";
                break;
            }
            if (window != 0) { e = "a window is still waiting for its commit"; break; }
            if (pf_pending >= 0) { e = "a prompt chunk is still in flight"; break; }
            pl_t[0] = pl_t[1] = 0;
            ok = backend.prefill_start(tok.data(), n, pos0, (int) buf, e);
            if (ok) pf_pending = (int) buf;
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
            const int64_t total = f.a, off = f.b;
            const uint64_t cap = kImagesHeader + (uint64_t) id.max_context * 24 + ((uint64_t) id.max_context + 4096) * 12 +
                                 (uint64_t) id.max_context * (uint64_t) id.n_embd * 4;
            if (off == 0) images.clear();
            if (total < (int64_t) kImagesHeader || (uint64_t) total > cap || off != (int64_t) images.size() ||
                f.payload.empty() || (uint64_t) off + f.payload.size() > (uint64_t) total) {
                images.clear();
                e = "bad image input piece";
                break;
            }
            if (window != 0) { images.clear(); e = "a window is still waiting for its commit"; break; }
            pl_t[0] = pl_t[1] = 0;
            if (off == 0) images.reserve((size_t) total);
            images.insert(images.end(), f.payload.begin(), f.payload.end());
            if ((int64_t) images.size() < total) { ok = true; break; }
            FrontImages im;
            ok = decode_images(images, id, im, e) && backend.images(im, e);
            images.clear();
            images.shrink_to_fit();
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

bool front_accept_reply(int fd, uint64_t seq, bool ok, const std::string& why, std::string& err) {
    return send_reply(fd, seq, ok, ok ? "" : "refused: " + why, err);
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

void write_images_prefix(uint8_t* p, const FrontImages& im) {
    put<uint32_t>(p, kImagesMagic);
    put<uint32_t>(p, 0);
    put<int64_t>(p, im.n);
    put<uint64_t>(p, (uint64_t) im.images.size());
    put<uint64_t>(p, (uint64_t) im.mrope.size());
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
    write_images_prefix(out.data(), im);
    uint8_t* p = out.data() + prefix;
    if (!im.mrope.empty()) { std::memcpy(p, im.mrope.data(), im.mrope.size() * sizeof(int32_t)); p += im.mrope.size() * sizeof(int32_t); }
    if (!im.rows.empty()) std::memcpy(p, im.rows.data(), im.rows.size() * sizeof(float));
    return out;
}

bool decode_images(const std::vector<uint8_t>& bytes, const LinkIdentity& id, FrontImages& im, std::string& why) {
    if (bytes.size() < kImagesHeader) { why = "short image input"; return false; }
    const uint8_t* p = bytes.data();
    if (get<uint32_t>(p) != kImagesMagic) { why = "not an image input"; return false; }
    (void) get<uint32_t>(p);
    const int64_t n = get<int64_t>(p);
    const uint64_t n_img = get<uint64_t>(p), n_mrope = get<uint64_t>(p), n_rows = get<uint64_t>(p);
    if (n < 1 || n > id.max_context) { why = "image input: bad prompt length"; return false; }
    // (every count bounded before it is multiplied)
    const uint64_t max_cells = (uint64_t) id.max_context + 4096;
    if (n_img > (uint64_t) n || n_mrope > max_cells * 3 || n_mrope % 3 != 0 || n_rows > (uint64_t) n * (uint64_t) id.n_embd) {
        why = "image input: bad counts";
        return false;
    }
    if (bytes.size() != kImagesHeader + n_img * 24 + n_mrope * sizeof(int32_t) + n_rows * sizeof(float)) {
        why = "image input: bad size";
        return false;
    }
    if ((n_img == 0) != (n_mrope == 0)) { why = "image input: a position table goes with images and only with them"; return false; }
    im.n = n;
    im.images.resize((size_t) n_img);
    int64_t end = 0;
    uint64_t rows = 0;
    for (ImageSpan& s : im.images) {
        s.start = get<int64_t>(p);
        s.hash = get<uint64_t>(p);
        s.rows = get<int64_t>(p);
        if (s.start < end || s.rows < 1 || s.rows > n - s.start) { why = "image input: images outside the prompt or out of order"; return false; }
        end = s.start + s.rows;
        rows += (uint64_t) s.rows;
    }
    if (rows * (uint64_t) id.n_embd != n_rows) { why = "image input: the rows do not match the images"; return false; }
    im.mrope.resize((size_t) n_mrope);
    if (n_mrope > 0) { std::memcpy(im.mrope.data(), p, (size_t) n_mrope * sizeof(int32_t)); p += n_mrope * sizeof(int32_t); }
    im.rows.resize((size_t) n_rows);
    if (n_rows > 0) std::memcpy(im.rows.data(), p, (size_t) n_rows * sizeof(float));
    return true;
}

bool RemoteFrontStage::call_raw(Op op, int64_t a, int64_t b, int64_t c,
                                const void* payload, size_t payload_len, int pass_fd, std::string& err) {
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
                        pass_fd, timeout_ms_, e)) {
        return broke(e);
    }
    const Recv r = recv_frame(fd_, reply_, nullptr, timeout_ms_, e);
    if (r == Recv::Eof) return broke("front link: the front stage worker closed the socket");
    if (r == Recv::Error) return broke(e);
    if (reply_.op != Op::Reply || reply_.seq != seq) return broke("front link: a reply out of order");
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
    put<uint32_t>(p, 0);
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
    if (!greeted_) { err = "front link: no hello yet"; return false; }
    // Never retain a full duplicate of a large vision request. Whole pieces
    // inside mRoPE/rows borrow the contiguous typed source; only a piece
    // spanning a segment boundary needs scratch. Keep the old number of RPCs
    // and exact wire bytes (including arbitrary chunk boundaries).
    const size_t prefix_size = images_prefix_size(im);
    const size_t pos_bytes = im.mrope.size() * sizeof(int32_t);
    const size_t row_bytes = im.rows.size() * sizeof(float);
    if (prefix_size > size_t(INT64_MAX) || pos_bytes > size_t(INT64_MAX) - prefix_size ||
        row_bytes > size_t(INT64_MAX) - prefix_size - pos_bytes) {
        err = "front link: image input too large";
        return false;
    }
    const size_t total = prefix_size + pos_bytes + row_bytes;
    if (total <= kLinkMaxPayload) {
        const auto bytes = encode_images(im);
        return call_raw(Op::Images, (int64_t)total, 0, 0, bytes.data(), total, -1, err);
    }
    std::vector<uint8_t> prefix(prefix_size);
    write_images_prefix(prefix.data(), im);
    const uint8_t* segs[] = {prefix.data(), reinterpret_cast<const uint8_t*>(im.mrope.data()),
                            reinterpret_cast<const uint8_t*>(im.rows.data())};
    const size_t sizes[] = {prefix.size(), pos_bytes, row_bytes};
    size_t seg = 0, within = 0;
    std::vector<uint8_t> scratch;
    for (size_t off = 0; off < total;) {
        const size_t len = std::min(kLinkMaxPayload, total - off);
        while (within == sizes[seg]) { ++seg; within = 0; }
        const uint8_t* bytes;
        if (len <= sizes[seg] - within) {
            bytes = segs[seg] + within;
            within += len;
        } else {
            scratch.resize(len);
            size_t done = 0;
            while (done < len) {
                while (within == sizes[seg]) { ++seg; within = 0; }
                const size_t take = std::min(len - done, sizes[seg] - within);
                std::memcpy(scratch.data() + done, segs[seg] + within, take);
                within += take;
                done += take;
            }
            bytes = scratch.data();
        }
        if (!call_raw(Op::Images, (int64_t)total, (int64_t)off, 0, bytes, len, -1, err)) return false;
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
