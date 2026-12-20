#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns CUDA
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <cuda_runtime.h>

namespace strata::core {

struct OnDevice {
    int previous = -1;
    cudaError_t err = cudaSuccess;
    explicit OnDevice(int device) {
        if (device < 0) return;
        int cur = 0;
        err = cudaGetDevice(&cur);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        if (cur != device) {
            err = cudaSetDevice(device);
            if (err == cudaSuccess) {
                previous = cur;
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    bool ok() const noexcept { return err == cudaSuccess; }
    ~OnDevice() {
        if (previous >= 0 && cudaSetDevice(previous) != cudaSuccess) {
            (void) cudaGetLastError();
        }
    }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace strata::core
