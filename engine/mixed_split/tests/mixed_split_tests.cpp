// CPU tests of the mixed-split seam: shared hand-off memory, the front link, and the worker process.
// Usage: mixed_split_tests <absolute path of mixed_split_mock_worker>

#include "stub_backend.hpp"
#include "strata/mixed_split/front_handoff.hpp"
#include "strata/mixed_split/front_placement.hpp"
#include "strata/mixed_split/front_runner.hpp"
#include "strata/mixed_split/position_delta.hpp"
#include "strata/mixed_split/worker_process.hpp"

#include <atomic>
#include <chrono>
#include <functional>
#include <limits>

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <dirent.h>
#include <sys/socket.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace strata::mixed_split;
using strata::mixed_split::test::StubBackend;
using strata::mixed_split::test::test_identity;

static int g_failed = 0;
#define CHECK(cond) \
    do { \
        if (!(cond)) { \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failed; \
        } \
    } while (0)

namespace {

struct Pair {
    int host = -1, worker = -1;
    Pair() {
        int p[2];
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, p) == 0) { host = p[0]; worker = p[1]; }
    }
    ~Pair() {
        if (host >= 0) ::close(host);
        if (worker >= 0) ::close(worker);
    }
    void close_host() { if (host >= 0) ::close(host); host = -1; }
    void close_worker() { if (worker >= 0) ::close(worker); worker = -1; }
};

bool make_region(SharedRegion& r) {
    std::string err;
    // slot 0: hand-off rows, slot 1: the ready word (64 bytes, as vanilla allocates it)
    return SharedRegion::create({8 * sizeof(float) * 16, 64}, r, err);
}

void test_front_placement() {
    CHECK(front_pipeline_host_core(0, "", {}).empty());
    CHECK(front_pipeline_host_core(-1, "first", {}).empty());
    CHECK(front_pipeline_host_core(2, "", {}) == "last");
    CHECK(front_pipeline_host_core(1, "first", {}) == "last");
    CHECK(front_pipeline_host_core(2, "last", {}) == "first");
    CHECK(front_pipeline_host_core(2, "sibling", {}) == "last");
    CHECK(front_pipeline_host_core(2, "first", {"--host-core", "sibling"}).empty());
    CHECK(front_pipeline_host_core(2, "first", {"--pool-workers", "4"}) == "last");
}

void test_shared_region() {
    SharedRegion a;
    std::string err;
    CHECK(SharedRegion::create({100, 8192, 64}, a, err));
    CHECK(a.valid() && a.slots() == 3);
    CHECK(a.bytes() == 4096 + 8192 + 4096);
    CHECK((static_cast<uint8_t*>(a.slot(1)) - static_cast<uint8_t*>(a.slot(0))) == 4096);
    CHECK((static_cast<uint8_t*>(a.slot(2)) - static_cast<uint8_t*>(a.slot(0))) == 4096 + 8192);
    CHECK(static_cast<uint8_t*>(a.slot(0))[0] == 0);
    std::memcpy(a.slot(2), "ready", 5);

    SharedRegion b;   // a second mapping of the same memory, as the other process has
    CHECK(SharedRegion::adopt(::dup(a.descriptor()), {100, 8192, 64}, b, err));
    CHECK(std::memcmp(b.slot(2), "ready", 5) == 0);
    static_cast<uint8_t*>(b.slot(0))[7] = 42;
    CHECK(static_cast<uint8_t*>(a.slot(0))[7] == 42);

    SharedRegion c;   // a slot table that does not match the descriptor is refused
    CHECK(!SharedRegion::adopt(::dup(a.descriptor()), {100, 8192}, c, err));
    CHECK(!c.valid());
    CHECK(!SharedRegion::create({}, c, err));
    CHECK(!SharedRegion::create({0}, c, err));
    CHECK(!SharedRegion::adopt(-1, {64}, c, err));
#if defined(MFD_ALLOW_SEALING) && defined(F_GET_SEALS)
    CHECK((::fcntl(a.descriptor(), F_GET_SEALS) & (F_SEAL_SHRINK | F_SEAL_GROW)) ==
          (F_SEAL_SHRINK | F_SEAL_GROW));
    CHECK(::ftruncate(a.descriptor(), 0) == -1 && errno == EPERM);
    CHECK(::ftruncate(a.descriptor(), (off_t)a.bytes() + 4096) == -1 && errno == EPERM);
    // A same-size unsealed memfd was previously accepted and could later
    // be truncated underneath a registered GPU mapping.
    int unsealed = ::memfd_create("strata-unsealed-test", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    CHECK(unsealed >= 0 && ::ftruncate(unsealed, (off_t)a.bytes()) == 0);
    const void* old = b.base();
    CHECK(!SharedRegion::adopt(unsealed, {100,8192,64}, b, err));
    CHECK(err.find("sealed") != std::string::npos);
    CHECK(b.valid() && b.base() == old && static_cast<uint8_t*>(b.slot(0))[7] == 42);
    CHECK(::fcntl(unsealed, F_GETFD) == -1 && errno == EBADF);
#endif
}

void test_link_round_trip() {
    Pair s;
    StubBackend backend;
    backend.check_identity = true;
    backend.expect = test_identity();
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });

    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    const int32_t toks[3] = {11, 22, 33};
    CHECK(!front.run(3, toks, 0, err));   // before the hello
    CHECK(front.hello(test_identity(), region, err));
    CHECK(!front.hello(test_identity(), region, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    const int32_t prompt[5] = {1, 2, 3, 4, 5};
    CHECK(front.prefill(prompt, 5, 0, true, err));
    CHECK(front.run(3, toks, 5, err));
    // the rows and the ready word the front stage wrote are visible through the host's own mapping
    uint32_t ready = 0;
    std::memcpy(&ready, region.slot(1), sizeof ready);
    CHECK(ready == 3);
    CHECK(static_cast<float*>(region.slot(0))[2] == 33.5f);
    CHECK(front.commit(2, err));
    CHECK(front.session(SessionOp::Snapshot, 7, 7, err));
    CHECK(front.shutdown(err));
    CHECK(front.broken());
    CHECK(!front.run(3, toks, 7, err));
    worker.join();
    CHECK(rc == 0);
    const std::vector<std::string> want = {"attach", "session 1 0 0", "prefill 5 0 last 5", "run 3 5 33", "commit 2",
                                           "session 3 7 7"};
    CHECK(backend.calls == want);
}

// The two-step accept the engine's worker uses: the region is mapped before the backend exists, a refused identity
// reaches the host as a failed hello, and an abandoned window lets the next one run.
void test_two_step_accept() {
    {
        Pair s;
        StubBackend backend;
        int rc = -1;
        std::string serr;
        std::thread worker([&] {
            LinkIdentity id;
            SharedRegion region;
            uint64_t seq = 0;
            if (front_accept(s.worker, id, region, seq, serr) != Recv::Ok) return;
            const bool same = id == test_identity() && region.valid() && region.slots() == 2;
            backend.region = std::move(region);
            if (!front_accept_reply(s.worker, seq, same, "identity mismatch", serr) || !same) return;
            rc = serve_front_greeted(s.worker, backend, id, serr);
        });
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(s.host, 5000);
        std::string err;
        CHECK(front.hello(test_identity(), region, err));
        const int32_t toks[2] = {5, 6};
        CHECK(front.run(2, toks, 0, err));
        CHECK(!front.run(2, toks, 0, err));                        // the first window was neither committed nor dropped
        CHECK(front.session(SessionOp::Abandon, 0, 0, err));
        CHECK(front.run(2, toks, 0, err));
        CHECK(front.commit(2, err));
        CHECK(!front.session((SessionOp) ((int32_t) kLastSessionOp + 1), 0, 0, err));   // past the last operation
        CHECK(front.shutdown(err));
        worker.join();
        CHECK(rc == 0);
        const std::vector<std::string> want = {"run 2 0 6", "session 6 0 0", "run 2 0 6", "commit 2"};
        CHECK(backend.calls == want);
    }
    {
        Pair s;
        std::string serr;
        bool refused = false;
        std::thread worker([&] {
            LinkIdentity id;
            SharedRegion region;
            uint64_t seq = 0;
            if (front_accept(s.worker, id, region, seq, serr) != Recv::Ok) return;
            refused = front_accept_reply(s.worker, seq, false, "another model", serr);
        });
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(s.host, 5000);
        std::string err;
        CHECK(!front.hello(test_identity(), region, err));
        CHECK(err.find("another model") != std::string::npos);
        CHECK(front.broken());
        worker.join();
        CHECK(refused);
    }
}

void test_fingerprint() {
    const std::string dir = "/tmp/strata-mixed-split-fp-" + std::to_string((long) ::getpid());
    CHECK(::mkdir(dir.c_str(), 0700) == 0);
    auto write = [&](const std::string& name, const std::string& text) {
        std::FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
        CHECK(f != nullptr);
        if (f) { std::fwrite(text.data(), 1, text.size(), f); std::fclose(f); }
    };
    write("index.txt", "blk.0.a 1\n");
    write("m.gguf", "12345");
    const uint64_t a = model_fingerprint(dir, {dir + "/m.gguf"});
    CHECK(a != 0 && a == model_fingerprint(dir, {dir + "/m.gguf"}));
    write("same-size-other.gguf", "54321");
    CHECK(a != model_fingerprint(dir, {dir + "/same-size-other.gguf"}));
    CHECK(::link((dir + "/m.gguf").c_str(), (dir + "/hardlink.gguf").c_str()) == 0);
    CHECK(a == model_fingerprint(dir, {dir + "/hardlink.gguf"}));
    CHECK(model_fingerprint(dir, {dir + "/missing"}) == 0);
    CHECK(model_fingerprint(dir, {dir}) == 0);  // a required input must be regular
    CHECK(model_fingerprint(dir + "/missing", {dir + "/m.gguf"}) == 0);
    CHECK(model_fingerprint({}, {}) == 0);
    CHECK(a != model_fingerprint(dir, {dir + "/m.gguf"}, "other rope layout"));
    const timespec mt[] = {{0, UTIME_OMIT}, {123456, 987654}};
    CHECK(::utimensat(AT_FDCWD, (dir + "/m.gguf").c_str(), mt, 0) == 0);
    CHECK(a != model_fingerprint(dir, {dir + "/m.gguf"}));  // same inode and size, mtime changed
    LinkIdentity bad = test_identity();
    bad.model_fingerprint = 0;
    std::string why;
    CHECK(!bad.valid(why));
    write("m.gguf", "123456");
    CHECK(a != model_fingerprint(dir, {dir + "/m.gguf"}));     // another model file
    write("m.gguf", "12345");
    write("index.txt", "blk.0.a 2\n");
    CHECK(a != model_fingerprint(dir, {dir + "/m.gguf"}));     // another pack
    CHECK(model_fingerprint(dir, {}) != model_fingerprint(dir, {dir + "/missing"}));
    (void) ::unlink((dir + "/index.txt").c_str());
    (void) ::unlink((dir + "/m.gguf").c_str());
    (void) ::unlink((dir + "/same-size-other.gguf").c_str());
    (void) ::unlink((dir + "/hardlink.gguf").c_str());
    (void) ::rmdir(dir.c_str());
}

void test_link_rules() {
    Pair s;
    StubBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    const int32_t toks[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    CHECK(front.hello(test_identity(), region, err));
    CHECK(!front.commit(1, err));                 // no window
    CHECK(err == "no window to commit");
    CHECK(!front.broken());                       // a refused operation does not close the link
    CHECK(!front.run(9, toks, 0, err));           // more rows than the hand-off holds
    CHECK(!front.run(2, toks, 262143, err));      // past the context
    CHECK(front.run(2, toks, 0, err));
    CHECK(!front.run(2, toks, 2, err));           // the first window was not committed
    CHECK(!front.prefill(toks, 3, 2, false, err));
    CHECK(!front.commit(3, err));                 // more than the window
    CHECK(front.run(2, toks, 0, err) == false);   // the bad commit above did not clear the window
    CHECK(front.commit(2, err));
    backend.fail_next_run = true;                 // a backend failure reaches the host with its message
    CHECK(!front.run(1, toks, 2, err));
    CHECK(err == "stub run failure");
    CHECK(!front.broken());
    CHECK(front.run(1, toks, 2, err));
    CHECK(front.session(SessionOp::Rollback, 2, 0, err));   // a session operation drops the open window
    CHECK(front.run(1, toks, 2, err));
    CHECK(front.commit(1, err));
    CHECK(!front.session((SessionOp) 99, 0, 0, err));
    s.close_host();                               // the host goes away: the worker's loop ends cleanly
    worker.join();
    CHECK(rc == 0);
}

void test_identity_refused() {
    Pair s;
    StubBackend backend;
    backend.check_identity = true;
    backend.expect = test_identity();
    backend.expect.front_end = 16;   // the worker loaded another split
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    CHECK(!front.hello(test_identity(), region, err));
    CHECK(front.broken());
    CHECK(err.find("identity mismatch") != std::string::npos);
    const int32_t t = 1;
    CHECK(!front.run(1, &t, 0, err));
    worker.join();
    CHECK(rc == 1);

    LinkIdentity bad = test_identity();   // refused on the host before anything is sent
    bad.front_end = 48;
    Pair s2;
    RemoteFrontStage front2(s2.host, 100);
    CHECK(!front2.hello(bad, region, err));
    CHECK(!front2.broken());
}

void test_protocol_errors() {
    {   // an operation before the hello ends the worker's loop with an error
        Pair s;
        StubBackend backend;
        int rc = -1;
        std::string serr, err;
        std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
        Frame f;
        f.op = Op::Commit;
        f.seq = 1;
        f.a = 1;
        CHECK(send_frame(s.host, f, -1, 1000, err));
        Frame rep;
        CHECK(recv_frame(s.host, rep, nullptr, 1000, err) == Recv::Ok);
        CHECK(rep.op == Op::Reply && rep.seq == 1 && rep.a == 1);
        worker.join();
        CHECK(rc == 1);
    }
    {   // bytes that are not a frame
        Pair s;
        StubBackend backend;
        int rc = -1;
        std::string serr;
        std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
        const char junk[48] = "this is not a front link frame at all, really.";
        CHECK(::send(s.host, junk, sizeof junk, MSG_NOSIGNAL) == (ssize_t) sizeof junk);
        worker.join();
        CHECK(rc == 1);
    }
    {   // the socket closes inside a frame
        Pair s;
        StubBackend backend;
        int rc = -1;
        std::string serr;
        std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
        const char part[10] = "SFL1";
        CHECK(::send(s.host, part, sizeof part, MSG_NOSIGNAL) == (ssize_t) sizeof part);
        s.close_host();
        worker.join();
        CHECK(rc == 1);
    }
}

// A malformed peer must not wrap position + count, and prompt payloads
// can be much larger than the speculative row limit. Check all token IDs.
void test_token_frame_bounds_and_contents() {
    struct ExactBackend : StubBackend {
        std::vector<int32_t> expected;
        bool prefill(const int32_t* ids, int64_t n, int64_t, bool, std::string&) override {
            return n == (int64_t)expected.size() &&
                   std::equal(expected.begin(), expected.end(), ids);
        }
        bool prefill_start(const int32_t* ids, int64_t n, int64_t pos, int, std::string& e) override {
            return prefill(ids, n, pos, false, e);
        }
    } backend;
    Pair s;
    SharedRegion region;
    CHECK(make_region(region));
    auto id = test_identity();
    id.max_context = 65536;
    backend.expected.resize(32768);
    for (size_t i = 0; i < backend.expected.size(); ++i)
        backend.expected[i] = static_cast<int32_t>(i * 147u ^ 0x8f432108u);
    int rc = -1;
    std::string serr, err;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    RemoteFrontStage front(s.host, 5000);
    CHECK(front.hello(id, region, err));
    const int32_t t = 123;
    const auto bad = std::numeric_limits<int64_t>::max();
    CHECK(!front.run(1, &t, bad, err));
    // Clear any incorrect legacy window so the next check can run even before the fix.
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(!front.pl_run(0, 1, &t, bad, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(!front.prefill(&t, 1, bad, true, err));
    CHECK(!front.prefill_start(&t, 1, bad, 0, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    const int64_t wrap_n = (INT64_C(1) << 62) + 1;
    CHECK(!front.prefill(&t, wrap_n, 0, true, err));
    CHECK(!front.prefill_start(&t, wrap_n, 0, 0, err));
    for (auto op : {Op::Run, Op::PlRun, Op::Prefill, Op::PfStart, Op::PfSync}) {
        Frame malformed;
        malformed.op = op;
        malformed.seq = 999;
        malformed.a = 1;
        malformed.payload = {1, 2, 3}; // not a whole token
        CHECK(send_frame(s.host, malformed, -1, 1000, err));
        Frame reply;
        CHECK(recv_frame(s.host, reply, nullptr, 1000, err) == Recv::Ok);
        CHECK(reply.op == Op::Reply && reply.a == 1);
    }
    CHECK(front.prefill(backend.expected.data(), backend.expected.size(), 0, true, err));
    CHECK(front.prefill_start(backend.expected.data(), backend.expected.size(), 32768, 0, err));
    CHECK(front.prefill_wait(0, err));
    CHECK(front.run(1, &t, 65535, err));
    CHECK(front.commit(1, err));
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Linux may fit two SCM_RIGHTS descriptors into CMSG_SPACE(sizeof(int))
// (padding). Reject the whole ambiguous frame, and close every received fd.
int count_open_fds() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0;
    while (::readdir(d)) ++n;
    ::closedir(d);
    return n;
}

void test_multiple_received_fds() {
    Pair payload, s;
    Frame f;
    f.op = Op::Commit;
    f.seq = 123;
    std::string err;
    CHECK(send_frame(payload.host, f, -1, 1000, err));
    uint8_t bytes[48];
    CHECK(::recv(payload.worker, bytes, sizeof bytes, MSG_WAITALL) == (ssize_t)sizeof bytes);
    SharedRegion region;
    CHECK(make_region(region));
    const int descriptors[2] = {region.descriptor(), region.descriptor()};
    alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof descriptors)]{};
    iovec iov{bytes, sizeof bytes};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = ctl;
    msg.msg_controllen = sizeof ctl;
    cmsghdr* c = CMSG_FIRSTHDR(&msg);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof descriptors);
    std::memcpy(CMSG_DATA(c), descriptors, sizeof descriptors);
    const int before = count_open_fds();
    CHECK(::sendmsg(s.host, &msg, MSG_NOSIGNAL) == (ssize_t)sizeof bytes);
    int fd = -1;
    CHECK(recv_frame(s.worker, f, &fd, 1000, err) == Recv::Error);
    CHECK(fd == -1);
    if (fd >= 0) ::close(fd);
    CHECK(count_open_fds() == before);
}

void test_forged_frame_fields_and_payload_descriptor() {
    std::string err;
    SharedRegion region; CHECK(make_region(region));
    Frame original;original.op=Op::Run;original.seq=123;original.a=1;original.payload={1,2,3,4};
    Pair encoded;
    CHECK(send_frame(encoded.host,original,-1,1000,err));
    uint8_t wire[52]{};
    CHECK(::recv(encoded.worker,wire,sizeof wire,MSG_WAITALL)==(ssize_t)sizeof wire);
    for(size_t reserved:{6u,44u}) {
        Pair s;wire[reserved]=1;
        CHECK(::send(s.host,wire,sizeof wire,MSG_NOSIGNAL)==(ssize_t)sizeof wire);
        Frame f;CHECK(recv_frame(s.worker,f,nullptr,1000,err)==Recv::Error);
        CHECK(err.find("reserved")!=std::string::npos);
        wire[reserved]=0;
    }
    // Ancillary rights attached to a later payload fragment must neither be
    // silently accepted nor leak an installed descriptor into the worker.
    {
        Pair s;
        CHECK(::send(s.host,wire,48,MSG_NOSIGNAL)==48);
        const int descriptor=region.descriptor();
        alignas(cmsghdr) char ctl[CMSG_SPACE(sizeof descriptor)]{};
        iovec iov{wire+48,4};msghdr msg{};
        msg.msg_iov=&iov;msg.msg_iovlen=1;msg.msg_control=ctl;msg.msg_controllen=sizeof ctl;
        auto* c=CMSG_FIRSTHDR(&msg);c->cmsg_level=SOL_SOCKET;c->cmsg_type=SCM_RIGHTS;c->cmsg_len=CMSG_LEN(sizeof descriptor);
        std::memcpy(CMSG_DATA(c),&descriptor,sizeof descriptor);
        const int before=count_open_fds();
        CHECK(::sendmsg(s.host,&msg,MSG_NOSIGNAL)==4);
        int fd=-1;Frame f;
        CHECK(recv_frame(s.worker,f,&fd,1000,err)==Recv::Error && fd==-1);
        CHECK(err.find("ancillary data inside payload")!=std::string::npos);
        CHECK(count_open_fds()==before);
    }
    // A successful hello reply is not arbitrary user-controlled metadata.
    // Each malformed variant breaks the link, not a recoverable model error.
    for(int mode=0;mode<5;++mode) {
        Pair s;
        std::thread worker([&] {
            Frame request;int fd=-1;std::string e;
            CHECK(recv_frame(s.worker,request,&fd,1000,e)==Recv::Ok);
            if(fd>=0)::close(fd);
            Frame reply;reply.op=Op::Reply;reply.seq=request.seq;
            if(mode==0)reply.a=2;
            if(mode==1)reply.b=1;
            if(mode==2)reply.c=1;
            if(mode==3)reply.payload={7};
            CHECK(send_frame(s.worker,reply,mode==4?region.descriptor():-1,1000,e));
        });
        RemoteFrontStage front(s.host,1000);
        CHECK(!front.hello(test_identity(),region,err) && front.broken());
        CHECK(err.find(mode==4?"unexpected descriptor":"invalid reply fields")!=std::string::npos);
        worker.join();
    }
}

void test_worker_lost_and_timeout() {
    {   // the worker goes away between two calls
        Pair s;
        StubBackend backend;
        SharedRegion region;
        CHECK(make_region(region));
        std::string serr, err;
        std::thread worker([&] {
            Frame f;
            int got = -1;
            (void) recv_frame(s.worker, f, &got, 2000, serr);   // takes the hello, answers, and dies
            if (got >= 0) ::close(got);
            Frame r;
            r.op = Op::Reply;
            r.seq = f.seq;
            (void) send_frame(s.worker, r, -1, 2000, serr);
            s.close_worker();
        });
        RemoteFrontStage front(s.host, 2000);
        CHECK(front.hello(test_identity(), region, err));
        worker.join();
        const int32_t t = 1;
        CHECK(!front.run(1, &t, 0, err));
        CHECK(front.broken());
        CHECK(!front.commit(1, err));
    }
    {   // a reply that does not come in time closes the link
        Pair s;
        StubBackend backend;
        backend.commit_sleep_ms = 400;
        int rc = -1;
        std::string serr, err;
        std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(s.host, 60);
        CHECK(front.hello(test_identity(), region, err));
        const int32_t t = 1;
        CHECK(front.run(1, &t, 0, err));
        CHECK(!front.commit(1, err));
        CHECK(err.find("timed out") != std::string::npos);
        CHECK(front.broken());
        s.close_host();
        worker.join();
    }
}

void test_send_coalesced_frame_partial_writes() {
    for (const bool send_descriptor : {false, true}) {
        Pair s;
        const int tiny = 4096;
        CHECK(::setsockopt(s.host, SOL_SOCKET, SO_SNDBUF, &tiny, sizeof tiny) == 0);
        SharedRegion region;
        CHECK(make_region(region));
        Frame req;
        req.op = Op::Images;
        req.seq = 0x34567890;
        req.a = 0x21456789;
        req.payload.resize(1u << 20);
        for (size_t i = 0; i < req.payload.size(); ++i) req.payload[i] = (uint8_t)(i * 131u + (i >> 8));
        bool sent = false;
        std::thread writer([&] {
            std::string werr;
            sent = send_frame(s.host, req, send_descriptor ? region.descriptor() : -1, 4000, werr);
        });
        Frame got;
        int fd = -1;
        std::string err;
        CHECK(recv_frame(s.worker, got, &fd, 4000, err) == Recv::Ok);
        writer.join();
        CHECK(sent);
        CHECK(got.op == req.op && got.seq == req.seq && got.a == req.a && got.payload == req.payload);
        if (send_descriptor) {
            CHECK(fd >= 0 && (::fcntl(fd, F_GETFD) & FD_CLOEXEC));
            SharedRegion peer;
            CHECK(SharedRegion::adopt(fd, region.slot_sizes(), peer, err));
            if (peer.valid()) {
                *static_cast<uint32_t*>(peer.slot(1)) = 12345;
                CHECK(*static_cast<uint32_t*>(region.slot(1)) == 12345);
            }
        } else CHECK(fd == -1);
    }
}

void test_send_deadline_when_worker_stops_reading() {
    Pair s;
    const int tiny = 4096;
    CHECK(::setsockopt(s.host, SOL_SOCKET, SO_SNDBUF, &tiny, sizeof tiny) == 0);
    Frame req;
    req.op = Op::Images;
    req.payload.assign(1u << 20, 0x53);
    // A worker stalled after the header must not keep the writer in a
    // blocking send() until this independent cleanup wakes it up.
    std::thread cleanup([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(350));
        (void)::shutdown(s.worker, SHUT_RDWR);
    });
    std::string err;
    CHECK(!send_frame(s.host, req, -1, 40, err));
    CHECK(err == "front link: timed out");
    cleanup.join();
}

void test_control_frame_contract() {
    for (bool fd_violation : {false,true}) {
        Pair s;
        StubBackend backend;
        int rc=-1;
        std::string serr,err;
        std::thread worker([&] { rc=serve_front(s.worker,backend,serr); });
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(s.host,2000);
        CHECK(front.hello(test_identity(),region,err));
        Frame bad;
        bad.op=Op::Session;
        bad.seq=900;
        bad.a=(int64_t)SessionOp::Reset;
        if(!fd_violation) bad.payload={0xaa};
        CHECK(send_frame(s.host,bad,fd_violation?region.descriptor():-1,2000,err));
        Frame reply;
        CHECK(recv_frame(s.host,reply,nullptr,2000,err)==Recv::Ok);
        CHECK(reply.seq==bad.seq && reply.a!=0);
        worker.join();
        CHECK(rc==1);
        CHECK(serr.find(fd_violation?"descriptor outside hello":"unexpected control payload")!=std::string::npos);
        CHECK(backend.calls==std::vector<std::string>({"attach"}));
    }
    // A zero-timeout call is genuinely nonblocking, not forbidden: a full
    // frame already on the socket must still be read successfully.
    Pair s;
    std::string err;
    Frame ready;
    ready.op=Op::Reply;ready.seq=77;ready.payload={1,2,3,4};
    CHECK(send_frame(s.host,ready,-1,0,err));
    Frame got;
    CHECK(recv_frame(s.worker,got,nullptr,0,err)==Recv::Ok && got.payload==ready.payload && got.seq==77);
}

void test_worker_device_env(const std::string& mock) {
    struct Env {
        const char* key;
        bool had = false;
        std::string saved;
        Env(const char* key, const char* value) : key(key) {
            if (const char* old = std::getenv(key)) { had = true; saved = old; }
            CHECK(::setenv(key, value, 1) == 0);
        }
        ~Env() { if (had) (void)::setenv(key, saved.c_str(), 1); else (void)::unsetenv(key); }
    };
    constexpr const char* uuid = "GPU-01234567-89ab-cdef-ab89-0123456789ab";
    Env rocr("ROCR_VISIBLE_DEVICES", "1");
    Env hip("HIP_VISIBLE_DEVICES", "4");
    Env gpu("GPU_DEVICE_ORDINAL", "6");
    Env cuda("CUDA_VISIBLE_DEVICES", "3");
    Env order("CUDA_DEVICE_ORDER", "FASTEST_FIRST");
    Env keep("STRATA_TEST_MIXED_ENV_KEEP", "keep");
    Env selected("STRATA_MIXED_CUDA_UUID", "gpu-01234567-89AB-cDeF-Ab89-0123456789AB");
    std::string err;
    WorkerProcess worker;
    CHECK(WorkerProcess::launch(mock, {"cuda-env", uuid}, 2000, worker, err));
    CHECK(worker.finish(err));
    const auto equal = [](const char* name, const char* value) {
        const char* got = std::getenv(name);
        return got && std::strcmp(got, value) == 0;
    };
    CHECK(equal(rocr.key,"1") && equal(hip.key,"4") && equal(gpu.key,"6") &&
          equal(cuda.key,"3") && equal(order.key,"FASTEST_FIRST"));
    for (const char* invalid : {"", "0", "GPU-01234567_89ab-cdef-ab89-0123456789ab",
                                "GPU-01234567-89ab-cdef-ab89-0123456789az"}) {
        CHECK(::setenv(selected.key, invalid, 1) == 0);
        WorkerProcess bad;
        CHECK(!WorkerProcess::launch(mock, {"exit3"}, 2000, bad, err));
        CHECK(!bad.started());
        CHECK(err.find("STRATA_MIXED_CUDA_UUID") != std::string::npos);
    }
}

void test_worker_closed_stdio(const std::string& mock) {
    for(unsigned mask=1;mask<8;++mask) {
        const pid_t pid=fork();CHECK(pid>=0);
        if(pid==0) {
            // Isolate inherited stdio changes from every other test. Ensure
            // the worker never occupies a reserved descriptor in the parent,
            // and early diagnostics can be written even with stderr absent.
            for(int fd=0;fd<3;++fd)if(mask&(1u<<fd))::close(fd);
            if(!(mask&4u)) {
                int d=::open("/dev/null",O_WRONLY|O_CLOEXEC);
                if(d<0||::dup2(d,2)<0)::_exit(10);
                if(d!=2)::close(d);
                (void)::fcntl(2,F_SETFD,FD_CLOEXEC); // also test CLOEXEC stderr
            }
            WorkerProcess w;std::string e;
            if(!WorkerProcess::launch(mock,{"stdio-probe"},2000,w,e)||w.socket()<=3||!w.finish(e))::_exit(11);
            for(int fd=0;fd<3;++fd)if((mask&(1u<<fd)) && ::fcntl(fd,F_GETFD)>=0)::_exit(12);
            WorkerProcess serve;
            if(!WorkerProcess::launch(mock,{"serve"},2000,serve,e))::_exit(13);
            SharedRegion r;if(!make_region(r))::_exit(14);
            RemoteFrontStage front(serve.socket(),1000);
            if(!front.hello(test_identity(),r,e)||!front.shutdown(e)||!serve.finish(e))::_exit(15);
            ::_exit(0);
        }
        int st=0;CHECK(waitpid(pid,&st,0)==pid && WIFEXITED(st) && WEXITSTATUS(st)==0);
    }
}

void test_worker_stdio(const std::string& mock) {
    int in[2], out[2], diag[2];
    CHECK(::pipe2(in, O_CLOEXEC) == 0);
    CHECK(::pipe2(out, O_CLOEXEC) == 0);
    CHECK(::pipe2(diag, O_CLOEXEC) == 0);
    CHECK(::write(in[1], "Q", 1) == 1);
    const int saved[] = {::fcntl(0, F_DUPFD_CLOEXEC, 3), ::fcntl(1, F_DUPFD_CLOEXEC, 3),
                         ::fcntl(2, F_DUPFD_CLOEXEC, 3)};
    CHECK(saved[0] >= 0 && saved[1] >= 0 && saved[2] >= 0);
    CHECK(::dup2(in[0], 0) == 0 && ::dup2(out[1], 1) == 1 && ::dup2(diag[1], 2) == 2);
    WorkerProcess w;
    std::string err;
    const bool launched = WorkerProcess::launch(mock, {"stdio-probe"}, 2000, w, err);
    for (int i = 0; i < 3; ++i) {
        CHECK(::dup2(saved[i], i) == i);
        (void)::close(saved[i]);
    }
    (void)::close(in[1]); (void)::close(out[1]); (void)::close(diag[1]);
    CHECK(launched);
    CHECK(w.finish(err));
    char b[64];
    CHECK(::read(in[0], b, sizeof b) == 1 && b[0] == 'Q');
    CHECK(::read(out[0], b, sizeof b) == 0);
    const ssize_t n = ::read(diag[0], b, sizeof b);
    CHECK(n == 26 && std::string(b, n > 0 ? (size_t)n : 0) == "early-stdout\nearly-stderr\n");
    (void)::close(in[0]); (void)::close(out[0]); (void)::close(diag[0]);
}

void test_serial_prefill_process(const std::string& mock) {
    std::string err;
    for (const bool serial : {false, true}) {
        SharedRegion r;
        CHECK(SharedRegion::create(front_handoff_slots(4096, 4096 * 32768, serial), r, err));
        CHECK(front_handoff_matches(r, 4096, 4096 * 32768));
        CHECK(!front_handoff_matches(r, 4096, 2048 * 32768));
        CHECK(r.slots() == (serial ? 5 : 6));
        CHECK(r.bytes() == 4 * 4096 + (serial ? 1U : 2U) * 4096 * 32768);
    }
    SharedRegion region;
    CHECK(SharedRegion::create(front_handoff_slots(4096, 32768, true), region, err));
    WorkerProcess w;
    CHECK(WorkerProcess::launch(mock, {"serial-prefill"}, 2000, w, err));
    RemoteFrontStage front(w.socket(), 2000);
    CHECK(front.hello(test_identity(), region, err));
    const int32_t tokens[] = {17, 119, 22, 98, 42, 9};
    const auto* row = static_cast<const float*>(region.slot(2));
    CHECK(front.prefill(tokens, 3, 0, false, err));
    CHECK(row[0] == 22.75f);
    CHECK(!front.prefill_start(tokens + 3, 2, 3, 1, err));
    CHECK(err.find("second slot") != std::string::npos);
    CHECK(!front.broken() && row[0] == 22.75f);
    CHECK(front.prefill(tokens + 3, 2, 3, true, err));
    CHECK(row[0] == 42.75f);
    CHECK(!front.prefill(tokens, 1, 3, false, err));  // reject stale position, leave shared row untouched
    CHECK(row[0] == 42.75f);
    CHECK(front.run(1, tokens + 5, 5, err));
    CHECK(static_cast<float*>(region.slot(0))[0] == 9.5f);
    CHECK(front.commit(1, err));
    CHECK(w.finish(err));
}

void test_worker_process(const std::string& mock) {
    std::string err;
    {   // a served request and a clean end
        WorkerProcess w;
        CHECK(WorkerProcess::launch(mock, {"serve"}, 5000, w, err));
        CHECK(w.started() && !w.ended());
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(w.socket(), 5000);
        CHECK(front.hello(test_identity(), region, err));
        const int32_t toks[2] = {7, 9};
        CHECK(front.run(2, toks, 0, err));
        CHECK(static_cast<float*>(region.slot(0))[1] == 9.5f);   // written by the other process
        CHECK(front.commit(2, err));
        CHECK(w.finish(err));
        int code = -1;
        CHECK(w.ended(&code) && code == 0);
    }
    {   // the worker refuses another model
        WorkerProcess w;
        CHECK(WorkerProcess::launch(mock, {"serve"}, 5000, w, err));
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(w.socket(), 5000);
        LinkIdentity other = test_identity();
        other.model_fingerprint ^= 1;
        CHECK(!front.hello(other, region, err));
        CHECK(!w.finish(err));
        CHECK(err.find("exit code 1") != std::string::npos);
    }
    {   // a worker that ends with a failure
        WorkerProcess w;
        CHECK(WorkerProcess::launch(mock, {"exit3"}, 5000, w, err));
        CHECK(!w.finish(err));
        CHECK(err.find("exit code 3") != std::string::npos);
    }
    {   // a worker that drains slowly is reported and left alone, and can be waited for again
        WorkerProcess w;
        CHECK(WorkerProcess::launch(mock, {"slow-exit"}, 50, w, err));
        const pid_t pid = w.pid();
        CHECK(!w.finish(err));
        CHECK(err.find("not signalled") != std::string::npos);
        CHECK(err.find(std::to_string((long) pid)) != std::string::npos);
        bool done = false;
        for (int i = 0; i < 100 && !done; ++i) done = w.finish(err);
        CHECK(done);
    }
    {
        WorkerProcess w;
        CHECK(!WorkerProcess::launch("relative/path", {}, 100, w, err));
        CHECK(!WorkerProcess::launch("/nonexistent/strata-mixed-split-worker", {}, 100, w, err));
        CHECK(!w.started());
    }
}

// token_key: the host's int64 prompt tokens and int32 checkpoint ids give the same key; length and order count.
void test_token_key() {
    const int64_t a64[4] = {248045, 846, 198, 7};
    const int32_t a32[4] = {248045, 846, 198, 7};
    const int32_t b32[4] = {248045, 846, 7, 198};
    CHECK(token_key(a64, 4) == token_key(a32, 4));
    CHECK(token_key(a32, 4) != token_key(b32, 4));
    CHECK(token_key(a32, 3) != token_key(a32, 4));
    CHECK(token_key(a32, 0) > 0);
    auto wire_reference = [](const int64_t* ids, int64_t n) {
        uint64_t h = UINT64_C(1469598103934665603);
        auto mix = [&](uint32_t v) {
            for (unsigned shift = 0; shift < 32; shift += 8) {
                h ^= (v >> shift) & 255u;
                h *= UINT64_C(1099511628211);
            }
        };
        for (int64_t i = 0; i < n; ++i) mix(uint32_t(ids[i]));
        mix(uint32_t(n));
        mix(uint32_t(uint64_t(n) >> 32));
        h &= UINT64_C(0x7fffffffffffffff);
        return int64_t(h ? h : 1);
    };
    std::vector<int64_t> mixed(4097);
    for (size_t i = 0; i < mixed.size(); ++i) mixed[i] = int64_t(i) * INT64_C(-7781477);
    for (int64_t n : {0, 1, 1023, 1024, 1025, 4096, 4097})
        CHECK(token_key(mixed.data(), n) == wire_reference(mixed.data(), n));
}

// Host prefix cache: compare against the historical wire algorithm after
// branches, differing token storage/types, images and steering changes.
void test_exact_prefix_keys() {
    ExactPrefixKey cache;
    std::vector<int32_t> ids(65537);
    for (size_t i=0; i<ids.size(); ++i) ids[i]=int32_t(i*979u^0xe677ba11u);
    std::vector<ImageKey> imgs{{5,1},{4097,2},{32770,3}};
    for (int64_t n : {1,4095,4096,4097,8193,65535,32771,65537,65537}) {
        CHECK(cache.key(ids.data(),n,true,imgs)==state_key(ids.data(),n,true,imgs));
        CHECK(cache.key(ids.data(),n,false,imgs)==state_key(ids.data(),n,false,imgs));
    }
    for (size_t changed : {size_t(0),size_t(4095),size_t(4096),size_t(32770),ids.size()-1}) {
        ids[changed]^=0x519;
        CHECK(cache.key(ids.data(),ids.size(),true,imgs)==state_key(ids.data(),ids.size(),true,imgs));
        std::vector<int64_t> wide(ids.begin(),ids.end());
        wide[changed]+=INT64_C(1)<<32; // the wire key uses the low 32 bits
        CHECK(cache.key(wide.data(),wide.size(),false,imgs)==state_key(wide.data(),wide.size(),false,imgs));
        imgs[0].hash++;
        CHECK(cache.key(ids.data(),4097,true,imgs)==state_key(ids.data(),4097,true,imgs));
    }
    std::vector<int32_t> large(ExactPrefixKey::kMaxTokens+1,100);
    CHECK(cache.key(large.data(),large.size(),true,imgs)==state_key(large.data(),large.size(),true,imgs));
    CHECK(cache.key(ids.data(),ids.size(),true,imgs)==state_key(ids.data(),ids.size(),true,imgs));
}

// Exercise lazy prefix keys across a large context, branch rollback, replacement
// history, steering and non-monotonic LRU lookups. Independent token_key is the
// existing stateless wire oracle.
void test_long_session_prefix_keys() {
    FrontSessionBook<int64_t, int> book(64, 1);
    std::vector<int32_t> ids(32771);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = int32_t(i * 919u ^ 0x8765ab00u);
    std::vector<ImageKey> images{{5, 11}, {1027, 42}, {32000, 77}};
    book.set_request_images(images);
    std::string err;
    CHECK(book.on_prefill(ids.data(), ids.size(), 0, err));
    auto check = [&]() {
        const int64_t n = book.history().size();
        const auto key = state_key(book.history().data(), n, book.steer(), book.images_held());
        CHECK(book.check(key, n, "snapshot", err));
        CHECK(!book.check(key ^ 1, n, "snapshot", err));
    };
    check();
    for (int64_t n : {32771, 1024, 8193, 31, 16384, 1025, 10000, 30000}) {
        auto key = state_key(ids.data(), n, true, images);
        book.put_part(key, n, int64_t(key));
    }
    CHECK(book.parts_on(32771, [](int64_t v) { return v; }).size() == 8);
    CHECK(book.parts_on(1024, [](int64_t v) { return v; }).size() == 2);
    book.set_steer(false);
    check();
    CHECK(book.parts_on(32771, [](int64_t v) { return v; }).empty());
    book.set_steer(true);
    ids.resize(1023);
    book.set_history(ids, images); // restores only the first image
    check();
    const int32_t proposal[4] = {1, 3, 5, 7};
    CHECK(book.on_pl_run(0, proposal, 4, 1023, err));
    CHECK(book.on_pl_commit(0, 4, err)); // crosses the cached prefix boundary
    check();
    CHECK(book.on_pl_undo(0, err));
    check();
    CHECK(book.on_pl_commit(0, 2, err));
    check();
    auto replacement = book.history();
    replacement[0] ^= 7;
    replacement.back() ^= 17;
    book.set_history(replacement, images);
    check();
    CHECK(book.parts_on(1025, [](int64_t v) { return v; }).empty());
    book.on_reset();
    check();
    book.set_request_images({});
    CHECK(book.on_prefill(proposal, 4, 0, err));
    check();
}

// The session operations the host sends for vanilla's checkpoints and conversation cache (Snapshot, Restore, Park,
// Unpark), through the link to the front stage's bookkeeping: the keys travel, a state is restored only for the tokens
// it was saved at, and anything out of step is refused with a message.
void test_session_ops() {
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    CHECK(front.hello(test_identity(), region, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    // turn 1: a prompt of 5, a window of 3 that keeps 2 -> the session holds 7 tokens
    std::vector<int32_t> conv = {1, 2, 3, 4, 5};
    CHECK(front.prefill(conv.data(), 5, 0, true, err));
    CHECK(front.session(SessionOp::Snapshot, token_key(conv.data(), 5), 5, err));          // Snapshot (mid-prompt)
    const int32_t win[3] = {6, 7, 99};
    CHECK(!front.run(3, win, 4, err));                                                     // not where the session is
    CHECK(err.find("out of step") != std::string::npos);
    CHECK(front.run(3, win, 5, err));
    CHECK(front.commit(2, err));
    conv.push_back(6);
    conv.push_back(7);
    CHECK(!front.session(SessionOp::Snapshot, token_key(conv.data(), 6), 6, err));         // wrong length
    std::vector<int32_t> other = conv;
    other[2] = 33;
    CHECK(!front.session(SessionOp::Snapshot, token_key(other.data(), 7), 7, err));        // other tokens
    CHECK(err.find("other tokens") != std::string::npos);
    CHECK(front.session(SessionOp::Snapshot, token_key(conv.data(), 7), 7, err));          // Snapshot (turn)
    CHECK(backend.book.parts() == 2);
    // Park the conversation (with its two checkpoints), start another one, Unpark the first: it is back at 7 tokens
    CHECK(!front.session(SessionOp::Park, token_key(conv.data(), 5), 5, err));             // not what it holds
    CHECK(front.session(SessionOp::Park, token_key(conv.data(), 7), 7, err));
    CHECK(backend.book.images() == 1);
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    const int32_t p2[4] = {40, 41, 42, 43};
    CHECK(front.prefill(p2, 4, 0, true, err));
    CHECK(front.session(SessionOp::Snapshot, token_key(p2, 4), 4, err));
    CHECK(front.session(SessionOp::Snapshot, token_key(p2, 2), 2, err) == false);          // (the session holds 4)
    CHECK(!front.session(SessionOp::Unpark, token_key(conv.data(), 6), 6, err));           // no such copy
    CHECK(front.session(SessionOp::Unpark, token_key(conv.data(), 7), 7, err));            // Unpark
    CHECK(backend.book.history() == conv);
    CHECK(backend.state == test::BookBackend::text(conv));
    CHECK(backend.book.images() == 0);                                                     // taken, as the host takes it
    CHECK(!front.session(SessionOp::Unpark, token_key(conv.data(), 7), 7, err));
    // Restore the mid-prompt checkpoint (it came back with the image even after the parts store moved on)
    CHECK(front.session(SessionOp::Restore, token_key(conv.data(), 5), 5, err));           // Restore
    CHECK(backend.book.history() == std::vector<int32_t>(conv.begin(), conv.begin() + 5));
    CHECK(backend.state == "1,2,3,4,5,");
    const int32_t nxt[1] = {8};
    CHECK(front.prefill(nxt, 1, 5, true, err));                                            // continues from 5
    CHECK(!front.session(SessionOp::Restore, token_key(conv.data(), 6), 6, err));          // never saved
    // the parts store keeps the 3 most recently used
    for (int k = 1; k <= 4; ++k) {
        CHECK(front.session(SessionOp::Reset, 0, 0, err));
        const int32_t t[1] = {100 + k};
        CHECK(front.prefill(t, 1, 0, true, err));
        CHECK(front.session(SessionOp::Snapshot, token_key(t, 1), 1, err));
    }
    CHECK(backend.book.parts() == 3);
    CHECK(!front.session(SessionOp::Restore, token_key(conv.data(), 5), 5, err));          // evicted: refused
    CHECK(!front.session(SessionOp::Rollback, 0, 0, err));                                 // no call site: refused
    CHECK(!front.session(SessionOp::Truncate, 0, 0, err));
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Report 0090: the host pins its checkpoint chain's root (program/conv_cache.hpp) and keeps it however many newer
// checkpoints come; the front stage must keep its part too.  A parked conversation's parts may go (its image has them).
void test_session_root_kept() {
    Pair s;
    test::BookBackend backend;   // keeps 3 parts
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    CHECK(front.hello(test_identity(), region, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    std::vector<int32_t> a = {1, 2};                                                  // the system prompt: the root at 2
    CHECK(front.prefill(a.data(), 2, 0, true, err));
    CHECK(front.session(SessionOp::Snapshot, token_key(a.data(), 2), 2, err));
    for (int32_t t = 3; t <= 8; ++t) {                                                // six more checkpoints of the same chain
        CHECK(front.prefill(&t, 1, (int64_t) a.size(), true, err));
        a.push_back(t);
        CHECK(front.session(SessionOp::Snapshot, token_key(a.data(), (int64_t) a.size()), (int64_t) a.size(), err));
    }
    CHECK(backend.book.parts() == 3);
    CHECK(front.session(SessionOp::Restore, token_key(a.data(), 2), 2, err));         // the root is still there
    CHECK(backend.book.history() == std::vector<int32_t>(a.begin(), a.begin() + 2));
    CHECK(!front.session(SessionOp::Restore, token_key(a.data(), 4), 4, err));        // a middle one went
    CHECK(front.session(SessionOp::Restore, token_key(a.data(), 8), 8, err));         // the newest stayed
    // park it, fill the store from another conversation: the parked chain's parts go first, and come back with Unpark
    CHECK(front.session(SessionOp::Park, token_key(a.data(), 8), 8, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    std::vector<int32_t> b;
    for (int32_t t = 50; t <= 52; ++t) {
        CHECK(front.prefill(&t, 1, (int64_t) b.size(), true, err));
        b.push_back(t);
        CHECK(front.session(SessionOp::Snapshot, token_key(b.data(), (int64_t) b.size()), (int64_t) b.size(), err));
    }
    CHECK(!front.session(SessionOp::Restore, token_key(a.data(), 2), 2, err));        // gone from the store ...
    CHECK(front.session(SessionOp::Unpark, token_key(a.data(), 8), 8, err));          // ... back with the image
    CHECK(front.session(SessionOp::Restore, token_key(a.data(), 2), 2, err));
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Drop: the host's conversation cache let a parked copy go (evicted, superseded, cleared or refused).  The front stage
// drops its copy, and an open window survives it: the cache can drop entries while the host runs a window.
void test_session_drop() {
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    CHECK(front.hello(test_identity(), region, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    std::vector<int32_t> a = {1, 2, 3};
    CHECK(front.prefill(a.data(), 3, 0, true, err));
    CHECK(front.session(SessionOp::Park, token_key(a.data(), 3), 3, err));
    CHECK(backend.book.images() == 1);
    const int32_t win[2] = {4, 5};
    CHECK(front.run(2, win, 3, err));                                                      // a window is open ...
    CHECK(front.session(SessionOp::Drop, token_key(a.data(), 3), 3, err));                // ... when the host drops A
    CHECK(backend.book.images() == 0);
    CHECK(front.commit(2, err));                                                           // the window still commits
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3, 4, 5}));
    CHECK(front.session(SessionOp::Drop, token_key(a.data(), 3), 3, err));                // no copy: not an error
    CHECK(!front.session(SessionOp::Unpark, token_key(a.data(), 3), 3, err));             // gone
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Steer: the control-vector switch.  A state saved with the vector off has another key than the same tokens with it
// on, so a parked copy or checkpoint is never restored under the wrong switch.
void test_session_steer() {
    CHECK(steer_key(12345, true) == 12345);
    CHECK(steer_key(12345, false) != 12345 && steer_key(12345, false) > 0);
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    CHECK(front.hello(test_identity(), region, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    std::vector<int32_t> a = {1, 2, 3};
    CHECK(front.session(SessionOp::Steer, 0, 0, err));                                     // a request with cvec=0
    CHECK(!backend.book.steer());
    CHECK(front.prefill(a.data(), 3, 0, true, err));
    const int64_t on = token_key(a.data(), 3), off = steer_key(on, false);
    CHECK(!front.session(SessionOp::Snapshot, on, 3, err));                                // the host's key says "on"
    CHECK(front.session(SessionOp::Snapshot, off, 3, err));
    CHECK(front.session(SessionOp::Park, off, 3, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(front.session(SessionOp::Steer, 1, 0, err));                                     // next request: cvec=1
    CHECK(!front.session(SessionOp::Unpark, on, 3, err));                                  // no copy computed with it on
    CHECK(!front.session(SessionOp::Restore, on, 3, err));
    CHECK(front.session(SessionOp::Unpark, off, 3, err));                                  // the off copy, asked for as such
    CHECK(!backend.book.steer());                                                          // the state's own switch
    CHECK(backend.book.history() == a);
    CHECK(front.session(SessionOp::Restore, off, 3, err));                                 // its checkpoint came back with it
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}


// image_key / state_key: the pictures below a prefix's length are part of its key; text keys are unchanged.
void test_image_key() {
    const int32_t ids[6] = {1, 248056, 248056, 248056, 2, 3};
    const std::vector<ImageKey> none, a = {{1, 0xaaaa}}, b = {{1, 0xbbbb}}, late = {{5, 0xaaaa}};
    const int64_t t = token_key(ids, 6);
    CHECK(image_key(t, none, 6) == t);
    CHECK(state_key(ids, 6, true, none) == t);
    CHECK(state_key(ids, 6, false, none) == steer_key(t, false));
    CHECK(state_key(ids, 6, true, a) != t);
    CHECK(state_key(ids, 6, true, a) != state_key(ids, 6, true, b));               // same tokens, other picture
    CHECK(state_key(ids, 6, true, a) != state_key(ids, 6, false, a));
    CHECK(state_key(ids, 5, true, late) == token_key(ids, 5));                       // a picture at or past n is not below it
    CHECK(state_key(ids, 1, true, a) == token_key(ids, 1));
    const std::vector<strata::mixed_split::ImageSpan> spans = {{1, 0xaaaa, 3}};
    CHECK(state_key(ids, 6, true, spans) == state_key(ids, 6, true, a));             // any type with start and hash
    CHECK(images_below(a, 1).empty() && images_below(a, 2) == a);
}

FrontImages picture(int64_t n, int64_t start, int64_t rows, uint64_t hash, int n_embd, float mark) {
    FrontImages im;
    im.n = n;
    im.images.push_back({start, hash, rows});
    im.mrope.assign(3 * 64, 0);
    for (size_t i = 0; i < im.mrope.size(); ++i) im.mrope[i] = (int32_t) (i / 3);
    im.rows.resize((size_t) rows * (size_t) n_embd);
    for (size_t i = 0; i < im.rows.size(); ++i) im.rows[i] = mark + (float) (i % 977);
    return im;
}

// Images over the link: the whole input arrives (in pieces past kLinkMaxPayload), a bad layout is refused without
// breaking the link, and a text request (no images, no table) passes.
void test_images_link() {
    Pair s;
    StubBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 10000);
    std::string err;
    const LinkIdentity id = test_identity();
    CHECK(front.hello(id, region, err));
    // 3,400 rows of 2,560 floats: about 35 MB, three pieces (crossing + full + tail)
    FrontImages big = picture(4000, 10, 3400, 0x1234, id.n_embd, 0.25f);
    const FrontImages sent = big;
    CHECK(encode_images(sent).size() > 2 * kLinkMaxPayload);
    const auto positions=std::move(big.mrope);
    CHECK(big.mrope.empty());
    CHECK(front.images_with_positions(big, positions, err));
    CHECK(backend.last_images.n == 4000 && backend.last_images.images.size() == 1);
    CHECK(backend.last_images.images[0].start == 10 && backend.last_images.images[0].rows == 3400 &&
          backend.last_images.images[0].hash == 0x1234);
    CHECK(backend.last_images.mrope == sent.mrope);
    CHECK(backend.last_images.rows == sent.rows);
    // two pictures
    FrontImages two = picture(100, 2, 4, 7, id.n_embd, 1.0f);
    two.images.push_back({20, 8, 3});
    two.rows.resize((size_t) 7 * (size_t) id.n_embd, 2.0f);
    CHECK(front.images(two, err));
    CHECK(backend.last_images.images.size() == 2 && backend.last_images.rows.size() == (size_t) 7 * id.n_embd);
    // refused layouts (the link stays up)
    FrontImages past = picture(12, 10, 4, 1, id.n_embd, 0.0f);   // rows past the prompt
    CHECK(!front.images(past, err));
    CHECK(err.find("outside the prompt") != std::string::npos);
    FrontImages overlap = picture(100, 2, 4, 7, id.n_embd, 0.0f);
    overlap.images.push_back({4, 8, 3});
    overlap.rows.resize((size_t) 7 * (size_t) id.n_embd);
    CHECK(!front.images(overlap, err));
    FrontImages short_rows = picture(100, 2, 4, 7, id.n_embd, 0.0f);
    short_rows.rows.pop_back();
    CHECK(!front.images(short_rows, err));
    FrontImages table_only;
    table_only.n = 5;
    table_only.mrope.assign(30, 0);
    CHECK(!front.images(table_only, err));
    CHECK(!front.broken());
    FrontImages text;   // a text request
    text.n = 5;
    CHECK(front.images(text, err));
    CHECK(backend.last_images.images.empty() && backend.last_images.mrope.empty());
    // a window open: the host drops it first (MixedSplitHost); the link refuses images over it
    const int32_t win[2] = {1, 2};
    CHECK(front.run(2, win, 0, err));
    CHECK(!front.images(text, err));
    CHECK(front.commit(2, err));
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Exercise a peer that fragments the *existing* wire at arbitrary byte
// boundaries, not just the sender's aligned max-payload chunks.
void test_fragmented_image_wire() {
    Pair s;
    StubBackend backend;
    int rc = -1;
    std::string serr, err;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    const auto id = test_identity();
    CHECK(front.hello(id, region, err));
    const auto im = picture(20, 2, 2, 0x1234, id.n_embd, 0.25f);
    const auto bytes = encode_images(im);
    uint64_t seq = 5000;
    auto piece = [&](size_t off, size_t len, int64_t total, bool expected) {
        Frame f;
        f.op = Op::Images;
        f.seq = ++seq;
        f.a = total;
        f.b = (int64_t) off;
        f.payload.assign(bytes.begin() + off, bytes.begin() + off + len);
        CHECK(send_frame(s.host, f, -1, 5000, err));
        Frame reply;
        CHECK(recv_frame(s.host, reply, nullptr, 5000, err) == Recv::Ok);
        CHECK(reply.op == Op::Reply && reply.seq == seq && (reply.a == 0) == expected);
    };
    // Split header/span at every byte. The position and float data also
    // straddle element boundaries (including the last byte).
    for (size_t off = 0; off < bytes.size();) {
        const size_t len = std::min(bytes.size() - off, off < 80 ? size_t(1) : size_t(127));
        piece(off, len, (int64_t) bytes.size(), true);
        off += len;
    }
    CHECK(backend.last_images.n == im.n && backend.last_images.mrope == im.mrope &&
          backend.last_images.rows == im.rows && backend.last_images.images.size() == 1);
    CHECK(backend.last_images.images[0].start == 2 && backend.last_images.images[0].hash == 0x1234);
    piece(0, 40, (int64_t)bytes.size(), true);
    piece(40, 24, (int64_t)bytes.size() + 1, false); // inconsistent total
    piece(40, 24, (int64_t)bytes.size(), false);     // cannot resume failed stream
    piece(0, 40, INT64_MAX, false);                 // huge advertised allocation but tiny real layout
    piece(0, 40, (int64_t)bytes.size(), true);
    CHECK(front.session(SessionOp::Reset, 0, 0, err)); // interrupted partial image
    piece(40, 24, (int64_t)bytes.size(), false);
    piece(0, bytes.size(), (int64_t)bytes.size(), true);
    CHECK(backend.last_images.rows == im.rows);
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);

    FrontImages decoded;
    CHECK(decode_images(bytes, id, decoded, err));
    CHECK(decoded.rows == im.rows);
    auto malformed = bytes;
    const uint64_t impossible = UINT64_MAX;
    std::memcpy(malformed.data() + 32, &impossible, sizeof impossible);
    auto huge = id;
    huge.max_context = INT64_MAX;
    CHECK(!decode_images(malformed, huge, decoded, err));
    CHECK(decoded.rows == im.rows); // unsuccessful decode never publishes a partial image
}

// Pictures in the front stage's keys: two requests with the same tokens and different pictures never share a state,
// and a session holding one picture is not continued by a request with another.
void test_session_images() {
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;
    CHECK(make_region(region));
    RemoteFrontStage front(s.host, 5000);
    std::string err;
    const LinkIdentity id = test_identity();
    CHECK(front.hello(id, region, err));
    const std::vector<int32_t> p = {1, 248056, 248056, 248056, 2, 3, 4};   // a picture of three rows at 1
    FrontImages a = picture(8, 1, 3, 0xaaaa, id.n_embd, 0.0f), b = picture(8, 1, 3, 0xbbbb, id.n_embd, 0.0f);
    const std::vector<ImageKey> ka = {{1, 0xaaaa}}, kb = {{1, 0xbbbb}};
    // request A: read, checkpoint, park
    CHECK(front.images(a, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(front.prefill(p.data(), 7, 0, true, err));
    CHECK(backend.book.images_held() == ka);
    CHECK(!front.session(SessionOp::Snapshot, token_key(p.data(), 7), 7, err));                 // the key without the picture
    CHECK(!front.session(SessionOp::Snapshot, state_key(p.data(), 7, true, kb), 7, err));      // another picture
    CHECK(front.session(SessionOp::Snapshot, state_key(p.data(), 7, true, ka), 7, err));
    CHECK(front.session(SessionOp::Park, state_key(p.data(), 7, true, ka), 7, err));
    // request B, the same tokens: A's state is neither restored nor continued
    CHECK(front.images(b, err));
    const int32_t more[1] = {5};
    CHECK(!front.prefill(more, 1, 7, true, err));                                                // the session holds A's picture
    CHECK(err.find("other pictures") != std::string::npos);
    CHECK(!front.session(SessionOp::Unpark, state_key(p.data(), 7, true, kb), 7, err));
    CHECK(!front.session(SessionOp::Restore, state_key(p.data(), 7, true, kb), 7, err));
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(front.prefill(p.data(), 7, 0, true, err));
    CHECK(backend.book.images_held() == kb);
    CHECK(front.session(SessionOp::Snapshot, state_key(p.data(), 7, true, kb), 7, err));
    // request A again (a second turn): its parked copy comes back with its picture and its checkpoint
    CHECK(front.images(a, err));
    CHECK(front.session(SessionOp::Unpark, state_key(p.data(), 7, true, ka), 7, err));
    CHECK(backend.book.images_held() == ka);
    CHECK(front.prefill(more, 1, 7, true, err));                                                 // continues A
    CHECK(backend.book.images_held() == ka);
    CHECK(front.session(SessionOp::Restore, state_key(p.data(), 7, true, ka), 7, err));
    CHECK(backend.book.images_held() == ka);
    // a text request after it: the session is reset, the keys are the plain token keys again
    FrontImages text;
    text.n = 3;
    CHECK(front.images(text, err));
    CHECK(!front.prefill(more, 1, 7, true, err));                                                // A's picture is below 7
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    const int32_t t3[3] = {7, 8, 9};
    CHECK(front.prefill(t3, 3, 0, true, err));
    CHECK(backend.book.images_held().empty());
    CHECK(front.session(SessionOp::Snapshot, token_key(t3, 3), 3, err));
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
}

// Pipelined windows over the link: a window per parity with its own hand-off and ready word, the asynchronous commit,
// the undo and the replayed commit, and the rules the worker enforces.
void test_pipelined_link() {
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;   // the engine's layout: hand-off 0, ready word 0, prompt rows, hand-off 1, ready word 1
    std::string err;
    CHECK(SharedRegion::create({8 * sizeof(float) * 16, 64, 4096, 8 * sizeof(float) * 16, 64}, region, err));
    RemoteFrontStage front(s.host, 5000);
    CHECK(front.hello(test_identity(), region, err));
    const int32_t prompt[4] = {1, 2, 3, 4};
    CHECK(front.prefill(prompt, 4, 0, true, err));
    const int32_t a[3] = {5, 6, 7}, b[2] = {8, 9}, a2[2] = {6, 70};
    CHECK(!front.pl_commit(0, 1, err));                     // nothing launched on parity 0
    CHECK(err == "no pipelined window of that parity to commit");
    CHECK(!front.pl_undo(1, err));
    CHECK(!front.pl_run(2, 3, a, 4, err));                  // no such parity (refused on the host)
    CHECK(!front.pl_run(0, 3, a, 3, err));                  // not where the session is
    CHECK(err.find("out of step") != std::string::npos);
    CHECK(front.pl_run(0, 3, a, 4, err));                   // A (parity 0)
    uint32_t ready = 0;
    std::memcpy(&ready, region.slot(1), sizeof ready);
    CHECK(ready == 103 && static_cast<float*>(region.slot(0))[2] == 7.25f);
    CHECK(!front.pl_commit(0, 4, err));                     // more than the window
    CHECK(front.pl_commit(0, 3, err));                      // A committed whole, speculatively
    CHECK(front.pl_run(1, 2, b, 7, err));                   // B (parity 1) behind it, through hand-off 1
    std::memcpy(&ready, region.slot(4), sizeof ready);
    CHECK(ready == 102 && static_cast<float*>(region.slot(3))[1] == 9.25f);
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3, 4, 5, 6, 7}));
    // A's verdict kept 1 draft (a = 1): B was a wrong guess.  Undo A's commit, replay it with its real count (2)
    CHECK(front.pl_undo(0, err));
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3, 4}));
    CHECK(front.pl_commit(0, 2, err));
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3, 4, 5, 6}));
    CHECK(!front.pl_commit(0, 2, err));                     // a second replay does not continue the session
    CHECK(!front.pl_run(1, 2, a2, 7, err));                 // the next window starts where the real commit ended
    CHECK(front.pl_run(0, 2, a2, 6, err));
    CHECK(front.pl_commit(0, 2, err));
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3, 4, 5, 6, 6, 70}));
    // a serial window or a session operation ends the pipelined windows: nothing is left to commit or undo
    CHECK(front.session(SessionOp::Abandon, 0, 0, err));
    CHECK(!front.pl_commit(0, 1, err));
    CHECK(!front.pl_undo(0, err));
    const int32_t w[1] = {11};
    CHECK(front.run(1, w, 8, err));
    CHECK(!front.pl_run(0, 1, w, 8, err));                  // the serial window waits for its commit
    CHECK(front.commit(1, err));
    backend.fail_next_run = true;                           // a failed launch leaves no window to commit
    CHECK(!front.pl_run(1, 1, w, 9, err));
    CHECK(err == "stub run failure");
    CHECK(!front.pl_commit(1, 1, err));
    CHECK(!front.broken());
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
    const std::vector<std::string> want = {"attach", "prefill 4 0 last 4", "pl_run 0 3 4 7", "pl_commit 0 3", "pl_run 1 2 7 9",
                                           "pl_undo 0", "pl_commit 0 2", "pl_run 0 2 6 70", "pl_commit 0 2",
                                           "session 6 0", "run 1 8 11", "commit 1"};
    CHECK(backend.calls == want);
}

// The front stage's window in flight: the call returns at the launch, the next call waits for the window's end and
// gets an error it ended with.
void test_window_runner() {
    WindowRunner r;
    std::string err;
    CHECK(r.settle(err));                                   // nothing ran yet
    // Inline capture remains alive across the early launch reply, and is
    // destroyed before settle publishes completion. Heap fallback for a
    // big captured job has the identical ownership contract.
    for (bool large : {false,true}) {
        std::shared_ptr<int> held=std::make_shared<int>(123);
        std::weak_ptr<int> observe=held;
        std::atomic<bool> finish{false};
        auto body=[p=std::move(held),&finish](const std::function<void()>& launched,std::string&) {
            launched();
            while(!finish.load()) std::this_thread::yield();
            return *p==123;
        };
        if (large) {
            struct Large { char pad[200]; } padding{};
            padding.pad[199]=19;
            CHECK(r.start([f=std::move(body),padding](const std::function<void()>& launched,std::string& e) mutable {
                return padding.pad[199]==19 && f(launched,e);
            },err));
        } else CHECK(r.start(std::move(body),err));
        CHECK(!observe.expired() && r.busy());
        finish.store(true);
        CHECK(r.settle(err) && observe.expired());
    }
    std::atomic<int> stage{0};
    std::atomic<bool> go{false};
    CHECK(r.start([&](const std::function<void()>& launched, std::string&) {
        stage = 1;
        launched();
        launched();                                         // (a second call does nothing)
        while (!go.load()) std::this_thread::yield();
        stage = 2;
        return true;
    }, err));
    CHECK(stage.load() == 1);                               // returned at the launch, the window still runs
    CHECK(r.busy());
    go = true;
    CHECK(r.settle(err));
    CHECK(stage.load() == 2 && !r.busy());
    // a failure before the launch is the start's
    err.clear();
    CHECK(!r.start([](const std::function<void()>&, std::string& e) { e = "no launch"; return false; }, err));
    CHECK(err == "no launch");
    CHECK(r.settle(err));                                   // reported once
    // a failure after the launch is the next call's
    err.clear();
    CHECK(r.start([](const std::function<void()>& launched, std::string& e) {
        launched();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        e = "layer 3 never rang";
        return false;
    }, err));
    CHECK(!r.settle(err));
    CHECK(err == "layer 3 never rang");
    CHECK(r.settle(err));
    // a job that ends without calling launched() and without an error
    CHECK(r.start([](const std::function<void()>&, std::string&) { return true; }, err));
    // start() settles the job before: its error reaches the start
    err.clear();
    CHECK(r.start([](const std::function<void()>& launched, std::string& e) {
        launched();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        e = "late";
        return false;
    }, err));
    bool ran = false;
    CHECK(!r.start([&](const std::function<void()>& launched, std::string&) { ran = true; launched(); return true; }, err));
    CHECK(err == "late" && !ran);
}

} // namespace

/// PfStart / PfWait: a prompt chunk read ahead into one of two row buffers (link protocol 4).
void test_prefill_ahead() {
    Pair s;
    test::BookBackend backend;
    int rc = -1;
    std::string serr;
    std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
    SharedRegion region;   // the engine's layout with the second prompt row buffer (slot 5)
    std::string err;
    CHECK(SharedRegion::create({8 * sizeof(float) * 16, 64, 4096, 8 * sizeof(float) * 16, 64, 4096}, region, err));
    RemoteFrontStage front(s.host, 5000);
    CHECK(front.hello(test_identity(), region, err));
    const int32_t c0[3] = {1, 2, 3}, c1[2] = {4, 5}, c2[2] = {6, 7};
    CHECK(!front.prefill_wait(0, err));                     // nothing in flight
    CHECK(err == "no prompt chunk in flight in that buffer");
    CHECK(!front.prefill_start(c0, 3, 0, 2, err));          // no such buffer (refused on the host)
    CHECK(front.prefill_start(c0, 3, 0, 0, err));           // chunk 0 into buffer 0
    CHECK(!front.prefill_start(c1, 2, 3, 1, err));          // one chunk in flight at a time
    CHECK(err == "a prompt chunk is still in flight");
    CHECK(!front.prefill_wait(1, err));                     // not the buffer in flight: that also ends it
    CHECK(front.prefill_start(c1, 2, 3, 1, err));           // chunk 1 into buffer 1, ahead
    CHECK(static_cast<float*>(region.slot(5))[0] == 5.75f && static_cast<float*>(region.slot(2))[0] == 3.75f);
    CHECK(front.prefill_wait(1, err));
    CHECK(!front.prefill_start(c2, 2, 4, 0, err));          // not where the session is
    CHECK(err.find("out of step") != std::string::npos);
    backend.fail_next_pf = true;                            // a failed read is reported by its wait
    CHECK(front.prefill_start(c2, 2, 5, 0, err));
    CHECK(!front.prefill_wait(0, err));
    CHECK(err == "stub prompt failure");
    CHECK(front.session(SessionOp::Reset, 0, 0, err));
    CHECK(front.prefill_start(c0, 3, 0, 0, err));           // a chunk nobody waits for: the next operation ends it
    CHECK(front.session(SessionOp::Abandon, 0, 0, err));
    CHECK(!front.prefill_wait(0, err));
    CHECK(backend.book.history() == std::vector<int32_t>({1, 2, 3}));
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc == 0);
    const std::vector<std::string> want = {"attach", "pf_start 3 0 0 3", "pf_start 2 3 1 5", "pf_wait 1", "pf_start 2 5 0 7",
                                           "pf_wait 0", "session 1 0", "pf_start 3 0 0 3", "session 6 0"};
    CHECK(backend.calls == want);
    if (backend.calls != want) for (const std::string& c : backend.calls) std::fprintf(stderr, "  call: %s\n", c.c_str());
}

// A read-ahead miss uses the same selected slot and position as the
// two-RPC path. A successful reply must follow the worker's actual wait,
// not merely the start receipt. Already in-flight chunks are not replaced.
void test_prefill_sync_slot() {
    struct Backend : test::BookBackend {
        int pending = -1;
        std::atomic<bool> inject{false};
        float value = 0;
        bool prefill_start(const int32_t* ids, int64_t n, int64_t pos, int buf, std::string& e) override {
            fail_next_pf=inject.exchange(false);
            if (!test::BookBackend::prefill_start(ids,n,pos,buf,e)) return false;
            pending = buf;
            value = (float)ids[n-1] + .75f;
            static_cast<float*>(region.slot(buf ? 5 : 2))[0] = -1234.f;
            return true;
        }
        bool prefill_wait(int buf, std::string& e) override {
            if (!test::BookBackend::prefill_wait(buf,e)) { pending=-1; return false; }
            if (pending != buf) { e="no deferred slot"; return false; }
            static_cast<float*>(region.slot(buf ? 5 : 2))[0] = value;
            pending=-1;
            return true;
        }
    } backend;
    Pair s;
    SharedRegion region;
    std::string err,serr;
    CHECK(SharedRegion::create({512,64,4096,512,64,4096},region,err));
    int rc=-1;
    std::thread worker([&] { rc=serve_front(s.worker,backend,serr); });
    RemoteFrontStage front(s.host,5000);
    CHECK(front.hello(test_identity(),region,err));
    const int32_t a[]={1,2,3}, b[]={4,5}, c[]={6,7};
    CHECK(front.prefill_sync_slot(a,3,0,0,err));
    CHECK(static_cast<float*>(region.slot(2))[0] == 3.75f);
    CHECK(!front.prefill_wait(0,err)); // no pending chunk after the combined fence
    CHECK(front.prefill_start(b,2,3,1,err));
    CHECK(static_cast<float*>(region.slot(5))[0] == -1234.f);
    CHECK(!front.prefill_sync_slot(c,2,5,0,err)); // cannot discard a real in-flight read
    CHECK(front.prefill_wait(1,err));
    CHECK(static_cast<float*>(region.slot(5))[0] == 5.75f);
    CHECK(front.prefill_sync_slot(c,2,5,1,err)); // miss may use either slot
    CHECK(static_cast<float*>(region.slot(2))[0] == 3.75f && static_cast<float*>(region.slot(5))[0] == 7.75f);
    CHECK(!front.prefill_sync_slot(c,2,7,2,err)); // invalid local parity
    CHECK(!front.prefill_sync_slot(c,2,6,0,err)); // wrong history
    backend.inject.store(true);
    CHECK(!front.prefill_sync_slot(c,2,7,0,err)); // actual completion failure
    CHECK(err=="stub prompt failure");
    CHECK(!front.prefill_wait(0,err));
    CHECK(front.session(SessionOp::Reset,0,0,err));
    CHECK(front.prefill_sync_slot(a,3,0,1,err));
    CHECK(static_cast<float*>(region.slot(5))[0] == 3.75f);
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc==0 && backend.pending==-1);
    CHECK(backend.book.history()==std::vector<int32_t>({1,2,3}));
    // A combined call has exactly one request frame, no hidden second RPC.
    Pair wire;
    std::thread peer([&] {
        Frame f; int got=-1; std::string e;
        CHECK(recv_frame(wire.worker,f,&got,1000,e)==Recv::Ok && f.op==Op::Hello);
        if(got>=0) ::close(got);
        Frame reply; reply.op=Op::Reply; reply.seq=f.seq;
        CHECK(send_frame(wire.worker,reply,-1,1000,e));
        CHECK(recv_frame(wire.worker,f,nullptr,1000,e)==Recv::Ok && f.op==Op::PfSync && f.a==3 && f.b==0 && f.c==1);
        CHECK(f.payload.size()==sizeof a && std::memcmp(f.payload.data(),a,sizeof a)==0);
        reply.seq=f.seq;
        CHECK(send_frame(wire.worker,reply,-1,1000,e));
        CHECK(recv_frame(wire.worker,f,nullptr,1000,e)==Recv::Ok && f.op==Op::Shutdown);
        reply.seq=f.seq;
        CHECK(send_frame(wire.worker,reply,-1,1000,e));
    });
    RemoteFrontStage remote(wire.host,1000);
    CHECK(remote.hello(test_identity(),region,err));
    CHECK(remote.prefill_sync_slot(a,3,0,1,err));
    CHECK(remote.shutdown(err));
    peer.join();
}

void test_prefill_wait_start() {
    struct Backend : test::BookBackend {
        int pending=-1; float value=0;
        bool prefill_start(const int32_t* ids, int64_t n, int64_t pos, int buf, std::string& e) override {
            if (!test::BookBackend::prefill_start(ids,n,pos,buf,e)) return false;
            pending=buf; value=(float)ids[n-1]+.75f;
            static_cast<float*>(region.slot(buf?5:2))[0]=-999.f;
            return true;
        }
        bool prefill_wait(int buf, std::string& e) override {
            if (!test::BookBackend::prefill_wait(buf,e)) { pending=-1; return false; }
            if (pending!=buf) { e="wrong pending slot"; return false; }
            static_cast<float*>(region.slot(buf?5:2))[0]=value;
            pending=-1; return true;
        }
    } backend;
    Pair s;
    SharedRegion region; std::string err,serr;
    CHECK(SharedRegion::create({512,64,4096,512,64,4096},region,err));
    int rc=-1;
    std::thread worker([&] { rc=serve_front(s.worker,backend,serr); });
    RemoteFrontStage front(s.host,5000);
    auto id=test_identity(); id.features=kLinkPfWaitStart;
    CHECK(front.hello(id,region,err));
    const int32_t a[]={1,2,3}, b[]={4,5}, c[]={6,7};
    CHECK(!front.prefill_wait_start(b,2,3,0,err));
    CHECK(front.prefill_start(a,3,0,0,err));
    CHECK(!front.prefill_wait_start(b,2,3,1,err));
    CHECK(front.prefill_wait_start(b,2,3,0,err));
    CHECK(static_cast<float*>(region.slot(2))[0]==3.75f && static_cast<float*>(region.slot(5))[0]==-999.f);
    CHECK(front.prefill_wait_start(c,2,5,1,err));
    CHECK(static_cast<float*>(region.slot(2))[0]==-999.f && static_cast<float*>(region.slot(5))[0]==5.75f);
    CHECK(front.prefill_wait(0,err));
    CHECK(static_cast<float*>(region.slot(2))[0]==7.75f);
    CHECK(front.session(SessionOp::Reset,0,0,err));
    backend.fail_next_pf=true;
    CHECK(front.prefill_start(a,3,0,1,err));
    CHECK(!front.prefill_wait_start(b,2,3,1,err)); // old chunk failed, next never launched
    CHECK(err=="stub prompt failure");
    CHECK(!front.prefill_wait(0,err));
    CHECK(front.shutdown(err));
    worker.join();
    CHECK(rc==0 && backend.pending==-1);
    CHECK(backend.book.history()==std::vector<int32_t>({1,2,3}));

    // A legacy v6 peer acknowledges the hello, but does not acknowledge the
    // optional feature. The configured host may not launch an unnegotiated op.
    Pair wire;
    std::thread peer([&] {
        Frame f; int got=-1; std::string e;
        CHECK(recv_frame(wire.worker,f,&got,1000,e)==Recv::Ok && f.op==Op::Hello);
        if(got>=0) ::close(got);
        Frame reply; reply.op=Op::Reply; reply.seq=f.seq;
        CHECK(send_frame(wire.worker,reply,-1,1000,e));
        CHECK(recv_frame(wire.worker,f,nullptr,1000,e)==Recv::Eof);
    });
    RemoteFrontStage remote(wire.host,1000);
    CHECK(!remote.hello(id,region,err));
    CHECK(remote.broken());
    CHECK(!remote.prefill_wait_start(a,3,0,0,err));
    wire.close_host(); peer.join();

    // A feature-enabled wire peer sees one frame for the combined operation.
    Pair combined;
    std::thread peer2([&] {
        Frame f; int got=-1; std::string e;
        CHECK(recv_frame(combined.worker,f,&got,1000,e)==Recv::Ok && f.op==Op::Hello);
        if(got>=0) ::close(got);
        Frame reply; reply.op=Op::Reply; reply.seq=f.seq; reply.b=kLinkPfWaitStart;
        CHECK(send_frame(combined.worker,reply,-1,1000,e));
        CHECK(recv_frame(combined.worker,f,nullptr,1000,e)==Recv::Ok && f.op==Op::PfWaitStart);
        CHECK(f.a==2 && f.b==3 && f.c==1 && f.payload.size()==sizeof b &&
              std::memcmp(f.payload.data(),b,sizeof b)==0);
        reply.seq=f.seq; reply.b=0;
        CHECK(send_frame(combined.worker,reply,-1,1000,e));
        CHECK(recv_frame(combined.worker,f,nullptr,1000,e)==Recv::Ok && f.op==Op::Shutdown);
        reply.seq=f.seq;
        CHECK(send_frame(combined.worker,reply,-1,1000,e));
    });
    RemoteFrontStage negotiated(combined.host,1000);
    CHECK(negotiated.hello(id,region,err));
    CHECK(negotiated.prefill_wait_start(b,2,3,1,err));
    CHECK(negotiated.shutdown(err));
    peer2.join();
}

void test_position_delta() {
    std::vector<int32_t> base(32769*3), next;
    for(size_t i=0;i<base.size();++i)base[i]=static_cast<int32_t>(i/3);
    auto verify=[&](const std::vector<int32_t>& a,const std::vector<int32_t>& b,PositionDelta expected) {
        const auto d=position_delta(a,b);
        CHECK(d.first==expected.first && d.count==expected.count);
        auto got=a;
        if(d.count)std::copy_n(b.begin()+d.first,d.count,got.begin()+d.first);
        CHECK(got==b);
    };
    verify(base,base,{});
    for(size_t row:{0u,1u,1023u,1024u,1025u,32768u}) {
        next=base;next[row*3+2]^=1;
        verify(base,next,{row*3,3});
        const auto reset=identity_position_delta(next);
        CHECK(reset.first==row*3 && reset.count==3 && next==base);
    }
    next=base;next[1023*3]^=1;next[1027*3+1]^=1;
    verify(base,next,{1023*3,5*3});
    next[32768*3+2]^=1;
    verify(base,next,{1023*3,(32769-1023)*3});
    CHECK(std::memcmp(base.data(),next.data(),base.size()*sizeof(int32_t))!=0);
    const auto reset=identity_position_delta(next);
    CHECK(reset.first==1023*3 && reset.count==(32769-1023)*3 && next==base);
    CHECK(identity_position_delta(next).count==0);
    // Two devices, second failed after writing one row. The next upload
    // must repair the FULL device identity, not a delta against host bytes.
    std::vector<int32_t> d0=base,d1=base;
    next=base;next[3073]^=1;
    auto delta=position_delta(base,next);
    int calls=0;
    auto fault=[&](PositionDelta range) {
        ++calls;
        if(calls==1) {
            std::copy_n(next.begin()+range.first,range.count,d0.begin()+range.first);
            d1.back()=123; // a partial/uncertain write anywhere in the table
            return false;
        }
        CHECK(range.first==0 && range.count==next.size());
        d0=d1=next;
        return true;
    };
    CHECK(upload_position_or_identity(next,delta,fault)==PositionUploadResult::repaired_identity);
    CHECK(calls==2 && next==base && d0==base && d1==base);
    calls=0;next[3]^=1;
    CHECK(upload_position_or_identity(next,{3,3},[&](PositionDelta){++calls;return false;})==PositionUploadResult::unrecoverable);
    CHECK(calls==2);
}

int main(int argc, char** argv) {
    test_front_placement();
    test_token_key();
    test_exact_prefix_keys();
    test_long_session_prefix_keys();
    test_pipelined_link();
    test_prefill_ahead();
    test_prefill_sync_slot();
    test_prefill_wait_start();
    test_position_delta();
    test_window_runner();
    test_session_ops();

    test_session_root_kept();
    test_session_drop();
    test_session_steer();
    test_image_key();
    test_images_link();
    test_fragmented_image_wire();
    test_session_images();
    test_shared_region();
    test_link_round_trip();
    test_link_rules();
    test_two_step_accept();
    test_fingerprint();
    test_identity_refused();
    test_protocol_errors();
    test_token_frame_bounds_and_contents();
    test_multiple_received_fds();
    test_forged_frame_fields_and_payload_descriptor();
    test_worker_lost_and_timeout();
    test_send_deadline_when_worker_stops_reading();
    test_control_frame_contract();
    test_send_coalesced_frame_partial_writes();
    {   // R44: sustained T=1 decode round-trip reusing serve_loop buffers + optimistic nonblocking I/O
        Pair s;
        StubBackend backend;
        int rc = -1;
        std::string serr;
        std::thread worker([&] { rc = serve_front(s.worker, backend, serr); });
        SharedRegion region;
        CHECK(make_region(region));
        RemoteFrontStage front(s.host, 5000);
        std::string err;
        CHECK(front.hello(test_identity(), region, err));
        CHECK(front.session(SessionOp::Reset, 0, 0, err));
        const int32_t prompt[4] = {10, 20, 30, 40};
        CHECK(front.prefill(prompt, 4, 0, true, err));
        for (int step = 0; step < 200; ++step) {
            const int32_t tok = 100 + step;
            CHECK(front.run(1, &tok, 4 + step, err));
            CHECK(static_cast<float*>(region.slot(0))[0] == static_cast<float>(tok) + 0.5f);
            CHECK(front.commit(1, err));
        }
        CHECK(front.shutdown(err));
        worker.join();
        CHECK(rc == 0);
    }
    {   // R44: zero-timeout recv_frame immediately times out cleanly on empty socket
        Pair s;
        Frame f;
        std::string err;
        const Recv r = recv_frame(s.host, f, nullptr, 0, err);
        CHECK(r == Recv::Error && err.find("timed out") != std::string::npos);
    }
    if (argc > 1) { test_worker_process(argv[1]); test_worker_device_env(argv[1]); test_worker_stdio(argv[1]); test_worker_closed_stdio(argv[1]); test_serial_prefill_process(argv[1]); }
    else std::fprintf(stderr, "note: no mock worker path given; the process tests were skipped\n");
    if (g_failed) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("mixed split tests passed\n");
    return 0;
}
