#pragma once
// Only this fixture's PRIVATE include path should ever resolve to this file.
#ifndef STRATA_VERIFY_HOST_MOCK
#error "verify_host_mock is not a CUDA runtime"
#endif

#include <atomic>
#include <thread>

using cudaGraphExec_t = void*;
using cudaStream_t = void*;
enum cudaError_t { cudaSuccess, cudaErrorInvalidValue, verify_mock_launch_failure, cudaErrorNotReady };
inline std::atomic<unsigned> verify_mock_launch_threads{0};
inline std::atomic<cudaGraphExec_t> verify_mock_blocked_exec{nullptr};
inline std::atomic<bool> verify_mock_entered{false}, verify_mock_release{true};
inline cudaError_t cudaSetDevice(int device) {
    thread_local const unsigned id = ++verify_mock_launch_threads;
    (void) id;
    return device == 0 ? cudaSuccess : cudaErrorInvalidValue;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t) {
    if (exec == verify_mock_blocked_exec.load()) {
        verify_mock_entered.store(true);
        while (!verify_mock_release.load()) std::this_thread::yield();
    }
    return *static_cast<const cudaError_t*>(exec);
}
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaErrorNotReady; }
