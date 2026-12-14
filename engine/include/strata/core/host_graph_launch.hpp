#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <functional>
#include <thread>
#include <utility>

namespace strata::core {

// Instrumented cudaGraphLaunch may block until device work completes. A graph
// which waits for CPU doorbells must therefore launch outside its service thread.
// The caller still services exactly the same graph and observes the real launch
// error before synchronizing or publishing its output.
class HostGraphLaunch {
public:
    HostGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream, int device,
                    bool threaded, std::function<void()> release_waits)
        : stream_(stream), release_waits_(std::move(release_waits)) {
        // Guard against null/invalidated graph handles so ROCm HIP never dereferences
        // a null hipGraphExec_t and callers receive a clean non-graph fallback error.
        if (graph == nullptr) {
            error_ = cudaErrorInvalidValue;
            return;
        }
        if (threaded) {
            pending_.store(true, std::memory_order_release);
            try {
                worker_ = std::thread([this, graph, device] {
                    auto error = cudaSetDevice(device);
                    if (error == cudaSuccess) error = cudaGraphLaunch(graph, stream_);
                    error_ = error;
                    pending_.store(false, std::memory_order_release);
                });
            } catch (...) {
                error_ = cudaErrorLaunchFailure;
                pending_.store(false, std::memory_order_release);
                throw;
            }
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
        if (!finished_ && release_waits_ && status() == cudaSuccess) release_waits_();
        if (worker_.joinable()) worker_.join();
    }

    bool pending() const { return pending_.load(std::memory_order_acquire); }
    cudaError_t status() const { return pending() ? cudaSuccess : error_; }
    cudaError_t query() const {
        if (pending()) return cudaErrorNotReady;
        if (error_ != cudaSuccess) return error_;
        return cudaStreamQuery(stream_);
    }
    cudaError_t finish() {
        if (worker_.joinable()) worker_.join();
        finished_ = true;
        return error_;
    }

private:
    cudaStream_t stream_;
    std::function<void()> release_waits_;
    std::atomic<bool> pending_{false};
    cudaError_t error_ = cudaSuccess;
    std::thread worker_;
    bool finished_ = false;
};

} // namespace strata::core
