#include "strata/core/flag_order.hpp"
#include <cassert>
#include <cstdio>
using namespace strata::core;

int main() {
    MockStream stream;
    uint32_t flag = 0, data = 0;
    FlagRaise slots[12]{};
#ifndef STRATA_TEST_BASELINE
    FlagCompletion completion;
#endif
    auto publish = [&](unsigned value, bool used, bool upload) {
#ifdef STRATA_TEST_BASELINE
        (void) upload;
        return raise_flag_b_ordered(used, &stream, &slots[value-1], &flag, value);
#else
        return raise_flag_b_ordered(used, &stream, &slots[value-1], &flag, value, &completion, upload);
#endif
    };
    assert(publish(1, false, false) == cudaSuccess && flag == 1 && stream.callbacks == 0);
    stream.queue.emplace_back([&] { data = 17; });
    assert(publish(2, true, true) == cudaSuccess);
    assert(publish(3, true, false) == cudaSuccess);
    assert(flag == 1 && data == 0 && stream.callbacks == 2);
    stream.finish_one();
    assert(data == 17 && flag == 1);
    stream.finish_one();
    assert(flag == 2);
    // Earlier DMA complete, but an older callback is still queued.
    // Do not bypass it: preserve callback slot lifetime on long windows.
    assert(publish(4, true, false) == cudaSuccess);
    assert(flag == 2 && stream.callbacks == 3);
    stream.drain();
    assert(flag == 4);
    for (unsigned value = 5; value <= 8; ++value)
        assert(publish(value, true, false) == cudaSuccess && flag == value);
    assert(stream.callbacks == 3);
    stream.queue.emplace_back([&] { data = 23; });
    assert(publish(9, true, true) == cudaSuccess);
    assert(publish(10, true, false) == cudaSuccess);
    assert(flag == 8 && data == 17);
    stream.drain();
    assert(flag == 10 && data == 23 && stream.callbacks == 5);
    // New window reuses flag values; completion identity cannot alias them.
    flag = 0;
    stream.queue.emplace_back([&] { data = 42; });
    assert(publish(1, true, true) == cudaSuccess);
    assert(publish(2, true, false) == cudaSuccess);
    assert(flag == 0 && data == 23);
    stream.drain();
    assert(flag == 2 && data == 42);
    // Failure must never publish readiness.
    stream.fail = true;
    assert(publish(11, true, true) == cudaErrorLaunchFailure && flag == 2);
    assert(publish(12, true, false) == cudaErrorLaunchFailure && flag == 2);
    std::puts("PASS: completed DMA skips empty callbacks; pending and failed DMA stay ordered");
}
