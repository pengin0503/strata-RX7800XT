// Join the library warm-up before the engine returns, including failed starts.
// An explicit exit() doesn't unwind main. Wait there as well unless the warm-up
// itself called exit. Publish the completion before launch (an immediate exit
// must not observe an unassigned std::thread or attempt a self-join).
#pragma once
#include <future>
#include <memory>
#include <thread>
#include <utility>

namespace strata::program::warmup {
namespace detail {
inline thread_local bool worker = false;
struct Flight {
    std::shared_future<void> done;
    void wait() const { if (!worker && done.valid()) done.wait(); }
    ~Flight() { wait(); }
};
inline Flight& current() { static Flight f; return f; }
}  // namespace detail

// One launcher, the engine main thread. The optional warm-up has no result.
class Scope {
    // Keep a separate handle: explicit exit on the worker can destroy the
    // process-exit handle even while main waits on this one.
    std::shared_future<void> done_;
public:
    Scope() = default;
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    template<class Fn> void start(Fn&& fn) {
        auto task = std::make_shared<std::packaged_task<void()>>(std::forward<Fn>(fn));
        auto& exit_guard = detail::current();
        exit_guard.wait();
        done_ = task->get_future().share();
        exit_guard.done = done_;
        auto run = [task] {
            detail::worker = true;
            (*task)();
            detail::worker = false;
        };
        // A thread creation failure need not prevent inference: perform the
        // same warm-up synchronously (no backend or precision change).
        std::thread t;
        try { t = std::thread(run); }
        catch (const std::system_error&) { run(); return; }
        t.detach();
    }
    void wait() const { if (done_.valid()) done_.wait(); }
    ~Scope() { wait(); }
};
}  // namespace strata::program::warmup
