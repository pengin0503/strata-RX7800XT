#include "strata/mixed_split/worker_process.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <poll.h>
#include <spawn.h>
#include <string_view>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <utility>

extern char** environ;

namespace strata::mixed_split {
namespace {

bool normalize_cuda_uuid(std::string_view value, std::string& out) {
    if (value.size() != 40 || (value[0] != 'G' && value[0] != 'g') ||
        (value[1] != 'P' && value[1] != 'p') || (value[2] != 'U' && value[2] != 'u') || value[3] != '-')
        return false;
    out = "GPU-";
    for (size_t i = 4; i < value.size(); ++i) {
        char c = value[i];
        if (i == 12 || i == 17 || i == 22 || i == 27) {
            if (c != '-') return false;
        } else {
            if (c >= 'A' && c <= 'F') c = (char)(c - 'A' + 'a');
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
        }
        out.push_back(c);
    }
    return true;
}

bool is_gpu_filter(std::string_view env) {
    const auto key = env.substr(0, env.find('='));
    return key == "ROCR_VISIBLE_DEVICES" || key == "HIP_VISIBLE_DEVICES" || key == "GPU_DEVICE_ORDINAL" ||
           key == "CUDA_VISIBLE_DEVICES" || key == "CUDA_DEVICE_ORDER";
}

struct ScopedPidFd {
    int fd = -1;
    explicit ScopedPidFd(pid_t pid) noexcept {
#ifdef SYS_pidfd_open
        fd = static_cast<int>(::syscall(SYS_pidfd_open, pid, 0u));
#else
        (void) pid;
#endif
    }
    ~ScopedPidFd() noexcept { close(); }
    ScopedPidFd(const ScopedPidFd&) = delete;
    ScopedPidFd& operator=(const ScopedPidFd&) = delete;
    void close() noexcept {
        if (fd >= 0) {
            (void) ::close(fd);
            fd = -1;
        }
    }
};

}  // namespace

WorkerProcess::WorkerProcess(WorkerProcess&& o) noexcept
    : fd_(o.fd_), pid_(o.pid_), drain_ms_(o.drain_ms_), reaped_(o.reaped_), status_(o.status_) {
    o.fd_ = -1; o.pid_ = -1; o.drain_ms_ = 0; o.reaped_ = false; o.status_ = 0;
}

WorkerProcess& WorkerProcess::operator=(WorkerProcess&& o) noexcept {
    if (this != &o) {
        if (pid_ > 0) {
            std::string err;
            if (!finish(err) && !reaped_) std::fprintf(stderr, "strata mixed split: %s\n", err.c_str());
        }
        close_socket();
        fd_ = o.fd_; pid_ = o.pid_; drain_ms_ = o.drain_ms_; reaped_ = o.reaped_; status_ = o.status_;
        o.fd_ = -1; o.pid_ = -1; o.drain_ms_ = 0; o.reaped_ = false; o.status_ = 0;
    }
    return *this;
}

WorkerProcess::~WorkerProcess() noexcept {
    if (pid_ <= 0) { close_socket(); return; }
    std::string err;
    if (!finish(err) && !reaped_)
        std::fprintf(stderr, "strata mixed split: %s\n", err.c_str());   // still running: named, never signalled
    pid_ = -1;
}

void WorkerProcess::close_socket() noexcept {
    if (fd_ >= 0) (void) ::close(fd_);
    fd_ = -1;
}

bool WorkerProcess::launch(const std::string& exe, const std::vector<std::string>& args, int drain_ms,
                           WorkerProcess& out, std::string& err) {
    if (out.started()) { err = "worker: already started"; return false; }
    if (exe.empty() || exe.front() != '/') { err = "worker: the executable path must be absolute"; return false; }
    if (drain_ms < 0) { err = "worker: negative drain time"; return false; }
    // An explicitly configured CUDA device belongs only to the front
    // process. Never mutate the ROCm host's visibility or ordering.
    std::vector<std::string> env_store;
    std::vector<char*> envp;
    char** child_env = environ;
    if (const char* requested = std::getenv("STRATA_MIXED_CUDA_UUID")) {
        std::string uuid;
        if (!normalize_cuda_uuid(requested, uuid)) {
            err = "worker: STRATA_MIXED_CUDA_UUID must be a full GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx UUID";
            return false;
        }
        for (char** entry = environ; entry && *entry; ++entry)
            if (!is_gpu_filter(*entry)) env_store.emplace_back(*entry);
        env_store.emplace_back("CUDA_VISIBLE_DEVICES=" + uuid);
        env_store.emplace_back("CUDA_DEVICE_ORDER=PCI_BUS_ID");
        envp.reserve(env_store.size() + 1);
        for (std::string& entry : env_store) envp.push_back(entry.data());
        envp.push_back(nullptr);
        child_env = envp.data();
    }
    int pair[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, pair) != 0) {
        err = std::string("worker: socketpair: ") + std::strerror(errno);
        return false;
    }
    auto fail = [&](const std::string& why) {
        if (pair[0] >= 0) (void) ::close(pair[0]);
        if (pair[1] >= 0) (void) ::close(pair[1]);
        err = why;
        return false;
    };
    // The child's end must not already be descriptor 3: dup2(3, 3) would keep its close-on-exec flag.
    if (pair[1] == kWorkerSocketFd) {
        const int moved = ::fcntl(pair[1], F_DUPFD_CLOEXEC, kWorkerSocketFd + 1);
        if (moved < 0) return fail(std::string("worker: fcntl: ") + std::strerror(errno));
        (void) ::close(pair[1]);
        pair[1] = moved;
    }
    posix_spawn_file_actions_t fa;
    if (::posix_spawn_file_actions_init(&fa) != 0) return fail("worker: spawn actions");
    int rc = ::posix_spawn_file_actions_adddup2(&fa, pair[1], kWorkerSocketFd);
    // Isolate the server's stdin and protocol stdout before exec, not
    // after argument parsing/runtime initialization in the other build.
    // All child diagnostics, including loader output, remain on stderr.
    if (rc == 0) rc = ::posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
    if (rc == 0) rc = ::posix_spawn_file_actions_adddup2(&fa, STDERR_FILENO, STDOUT_FILENO);
    std::vector<std::string> store;
    store.push_back(exe);
    for (const auto& a : args) store.push_back(a);
    std::vector<char*> argv;
    for (auto& a : store) argv.push_back(a.data());
    argv.push_back(nullptr);
    pid_t pid = -1;
    if (rc == 0) rc = ::posix_spawn(&pid, exe.c_str(), &fa, nullptr, argv.data(), child_env);
    (void) ::posix_spawn_file_actions_destroy(&fa);
    if (rc != 0) return fail("worker: cannot start " + exe + ": " + std::strerror(rc));
    (void) ::close(pair[1]);
    out.close_socket();
    out.fd_ = pair[0];
    out.pid_ = pid;
    out.drain_ms_ = drain_ms;
    out.reaped_ = false;
    out.status_ = 0;
    return true;
}

bool WorkerProcess::ended(int* exit_code) {
    if (pid_ <= 0) return true;
    if (!reaped_) {
        int st = 0;
        pid_t r;
        do { r = ::waitpid(pid_, &st, WNOHANG); } while (r < 0 && errno == EINTR);
        if (r == pid_) { reaped_ = true; status_ = st; }
        else if (r < 0) { reaped_ = true; status_ = -1; }   // not our child any more: nothing left to wait for
    }
    if (reaped_ && exit_code != nullptr) *exit_code = (status_ != -1 && WIFEXITED(status_)) ? WEXITSTATUS(status_) : -1;
    return reaped_;
}

bool WorkerProcess::finish(std::string& err) {
    err.clear();
    close_socket();   // the worker's serve loop ends on this
    if (pid_ <= 0) return true;
    int code = -1;
    if (!ended(&code)) {
        const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(drain_ms_);
        ScopedPidFd pfd(pid_);
        int polls = 0;
        while (!ended(&code)) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= until) {
                err = "the front stage worker is still running after " + std::to_string(drain_ms_) +
                      " ms; it was not signalled, PID " + std::to_string((long) pid_);
                return false;
            }
            const auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(until - now).count();
            if (pfd.fd >= 0) {
                const int wait_ms = static_cast<int>(
                    std::min<long long>(std::max<long long>(rem_ms, 1), std::numeric_limits<int>::max()));
                struct pollfd pf{pfd.fd, POLLIN, 0};
                const int pr = ::poll(&pf, 1, wait_ms);
                if (pr < 0 && errno != EINTR) pfd.close();   // fall back to bounded sleep
            } else {
                const long long step_ms = polls < 5 ? 1 : 5;
                ++polls;
                std::this_thread::sleep_for(std::chrono::milliseconds(std::min<long long>(step_ms, std::max<long long>(rem_ms, 1))));
            }
        }
    }
    if (code != 0) {
        if (code < 0 && status_ != -1 && WIFSIGNALED(status_)) {
            err = "the front stage worker ended abnormally (signal " + std::to_string(WTERMSIG(status_)) + ")";
        } else {
            err = code < 0 ? "the front stage worker ended abnormally"
                           : "the front stage worker ended with exit code " + std::to_string(code);
        }
        return false;
    }
    return true;
}

} // namespace strata::mixed_split
