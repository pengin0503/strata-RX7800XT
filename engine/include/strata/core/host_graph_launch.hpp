#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <thread>
#include <utility>

namespace strata::core {

// One lazy launcher per verifier. The caller owns every job's result storage
// until wait() returns. Never queue a second job behind a graph that may be
// waiting for its own caller's CPU doorbells; use a separate worker instead.
class HostGraphLaunchWorker {
public:
    HostGraphLaunchWorker() = default;
    HostGraphLaunchWorker(const HostGraphLaunchWorker&) = delete;
    HostGraphLaunchWorker& operator=(const HostGraphLaunchWorker&) = delete;
    ~HostGraphLaunchWorker() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        work_.notify_one();
        if (thread_.joinable()) thread_.join();
    }

    bool submit(cudaGraphExec_t graph, cudaStream_t stream, int device,
                std::atomic<bool>& pending, cudaError_t& error) {
        if (graph == nullptr) {
            error = cudaErrorInvalidValue;
            pending.store(false, std::memory_order_release);
            return false;
        }
        std::lock_guard<std::mutex> lock(mu_);
        if (job_.pending || stop_) return false;
        if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
        pending.store(true, std::memory_order_release);
        job_ = Job{graph, stream, device, &pending, &error};
        work_.notify_one();
        return true;
    }

    void wait(const std::atomic<bool>& pending) {
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [&] { return !pending.load(std::memory_order_acquire); });
    }

private:
    struct Job {
        cudaGraphExec_t graph = nullptr;
        cudaStream_t stream = nullptr;
        int device = 0;
        std::atomic<bool>* pending = nullptr;
        cudaError_t* error = nullptr;
    };
    void run() {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            work_.wait(lock, [&] { return stop_ || job_.pending != nullptr; });
            if (!job_.pending) return;
            const Job job = job_;
            lock.unlock();
            auto error = cudaSetDevice(job.device);
            if (error == cudaSuccess) error = cudaGraphLaunch(job.graph, job.stream);
            if (error != cudaSuccess) (void) cudaGetLastError();
            lock.lock();
            *job.error = error;
            job.pending->store(false, std::memory_order_release);
            job_ = Job{};
            done_.notify_all();
        }
    }
    std::mutex mu_;
    std::condition_variable work_, done_;
    Job job_;
    bool stop_ = false;
    std::thread thread_;
};

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits,
                    HostGraphLaunchWorker* reuse = nullptr)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        // Guard against null/invalidated graph handles so ROCm HIP never dereferences
        // a null hipGraphExec_t and callers receive a clean non-graph fallback error.
        if (graph == nullptr) {
            error_ = cudaErrorInvalidValue;
            return;
        }
        if (threaded) {
            pending_.store(true, std::memory_order_release);
            // Nothing points at this launch until submission succeeds.
            // Thread creation failure propagates to the caller; there is
            // no constructed object on which to publish a launch status.
            if (reuse && reuse->submit(graph, stream_, device, pending_, error_)) {
                reused_ = reuse;
                return;
            }
            worker_ = std::thread([this, graph, device] {
                auto error = cudaSetDevice(device);
                if (error == cudaSuccess) error = cudaGraphLaunch(graph, stream_);
                error_ = error;
                pending_.store(false, std::memory_order_release);
            });
        } else {
            error_ = cudaGraphLaunch(graph, stream_);
        }
    }
    HostGraphLaunch(const HostGraphLaunch&) = delete;
    HostGraphLaunch& operator=(const HostGraphLaunch&) = delete;

    ~HostGraphLaunch() {
        // Even an inline launch returns before the graph has consumed its
        // doorbells. Release on abandoned service, but not for a rejected
        // submission. A pending worker may itself be blocked on these waits.
        if (!finished_ && release_waits_ && status() == cudaSuccess) {
            try { release_waits_(); } catch (...) {}
        }
        join_worker();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const { return pending() ? cudaSuccess : error_; }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        join_worker();
        finished_ = true;
        return error_;
    }

private:
    void join_worker() {
        if (reused_) { reused_->wait(pending_); reused_ = nullptr; }
        if (worker_.joinable()) worker_.join();
    }
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
    HostGraphLaunchWorker* reused_ = nullptr;
    bool finished_ = false;
};

} // namespace strata::core
