#pragma once
#include <deque>
#include <functional>
using cudaError_t = int;
constexpr int cudaSuccess = 0, cudaErrorLaunchFailure = 1, cudaErrorInvalidValue = 2;
struct MockStream {
    std::deque<std::function<void()>> queue;
    unsigned callbacks = 0;
    bool fail = false;
    void finish_one() { auto fn = std::move(queue.front()); queue.pop_front(); fn(); }
    void drain() { while (!queue.empty()) finish_one(); }
};
using cudaStream_t = MockStream*;
inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, void (*fn)(void*), void* arg) {
    if (stream->fail) return cudaErrorLaunchFailure;
    ++stream->callbacks;
    stream->queue.emplace_back([=] { fn(arg); });
    return cudaSuccess;
}
