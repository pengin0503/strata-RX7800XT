// A front stage worker without a GPU, for the process tests.  Modes: serve | exit3 | slow-exit

#include "stub_backend.hpp"
#include "strata/mixed_split/front_handoff.hpp"
#include "strata/mixed_split/worker_process.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

int main(int argc, char** argv) {
    using namespace strata::mixed_split;
    const char* mode = argc > 1 ? argv[1] : "serve";
    if (std::strcmp(mode, "exit3") == 0) return 3;
    if (std::strcmp(mode, "stdio-probe") == 0) {
        // These accesses happen at program entry, before an engine could
        // protect its own API transport. Simulate early loader diagnostics.
        char c = 0;
        const ssize_t n = ::read(STDIN_FILENO, &c, 1);
        constexpr char out[] = "early-stdout\n", err[] = "early-stderr\n";
        const ssize_t out_n = ::write(STDOUT_FILENO, out, sizeof(out) - 1);
        const ssize_t err_n = ::write(STDERR_FILENO, err, sizeof(err) - 1);
        return n == 0 && out_n == sizeof(out) - 1 && err_n == sizeof(err) - 1 ? 0 : 9;
    }
    if (std::strcmp(mode, "cuda-env") == 0) {
        const char* uuid = std::getenv("CUDA_VISIBLE_DEVICES");
        const char* order = std::getenv("CUDA_DEVICE_ORDER");
        const char* inherited = std::getenv("STRATA_TEST_MIXED_ENV_KEEP");
        return argc == 3 && uuid && std::strcmp(uuid, argv[2]) == 0 &&
            order && std::strcmp(order, "PCI_BUS_ID") == 0 &&
            inherited && std::strcmp(inherited, "keep") == 0 &&
            !std::getenv("ROCR_VISIBLE_DEVICES") && !std::getenv("HIP_VISIBLE_DEVICES") &&
            !std::getenv("GPU_DEVICE_ORDINAL") ? 0 : 8;
    }
    if (std::strcmp(mode, "serial-prefill") == 0) {
        struct SerialPrefill : test::BookBackend {
            bool attach(const LinkIdentity& id, SharedRegion&& r, std::string& e) override {
                if (!front_handoff_matches(r, 4096, 32768) || r.slots() != 5) { e = "wrong hand-off"; return false; }
                return BookBackend::attach(id, std::move(r), e);
            }
            bool prefill(const int32_t* tokens, int64_t n, int64_t pos0, bool last, std::string& e) override {
                if (!BookBackend::prefill(tokens, n, pos0, last, e)) return false;
                *(static_cast<float*>(region.slot(2))) = (float)tokens[n - 1] + 0.75f;
                return true;
            }
            bool prefill_start(const int32_t*, int64_t, int64_t, int, std::string& e) override {
                e = "read-ahead is unavailable without its second slot";
                return false;
            }
        } backend;
        backend.check_identity = true;
        backend.expect = test::test_identity();
        std::string err;
        return serve_front(kWorkerSocketFd, backend, err);
    }
    test::StubBackend backend;
    backend.check_identity = true;
    backend.expect = test::test_identity();
    std::string err;
    const int rc = serve_front(kWorkerSocketFd, backend, err);
    if (rc != 0) std::fprintf(stderr, "mock worker: %s\n", err.c_str());
    if (std::strcmp(mode, "slow-exit") == 0) ::usleep(400 * 1000);   // a worker that drains slowly after the socket closed
    return rc;
}
