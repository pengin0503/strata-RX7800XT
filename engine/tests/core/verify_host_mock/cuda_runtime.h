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
inline std::atomic<unsigned> verify_mock_launch_threads{0}, verify_mock_cleared_errors{0};
inline thread_local cudaError_t verify_mock_last_error = cudaSuccess;
inline cudaError_t cudaGetLastError() {
    const auto error = verify_mock_last_error;
    verify_mock_last_error = cudaSuccess;
    if (error != cudaSuccess) ++verify_mock_cleared_errors;
    return error;
}
inline std::atomic<cudaGraphExec_t> verify_mock_blocked_exec{nullptr};
inline std::atomic<bool> verify_mock_entered{false}, verify_mock_release{true};
inline cudaError_t cudaSetDevice(int device) {
    thread_local const unsigned id = ++verify_mock_launch_threads;
    (void) id;
    if (device == 0) return cudaSuccess;
    return verify_mock_last_error = cudaErrorInvalidValue;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t) {
    if (exec == verify_mock_blocked_exec.load()) {
        verify_mock_entered.store(true);
        while (!verify_mock_release.load()) std::this_thread::yield();
    }
    const auto error = *static_cast<const cudaError_t*>(exec);
    if (error != cudaSuccess) verify_mock_last_error = error;
    return error;
}
inline cudaError_t cudaStreamQuery(cudaStream_t) { return cudaErrorNotReady; }
