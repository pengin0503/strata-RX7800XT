// No GPU headers: drive the slice-local device query with a counting runtime.
#include <cstdio>
#include <initializer_list>

namespace {
constexpr int cudaSuccess = 0;
int current = 0, status = 0, calls = 0;
int cudaGetDevice(int* out) {
    ++calls;
    if (status == cudaSuccess) *out = current;
    return status;
}
#include "../src/kernels/cuda/fused_gr_device.cuh"
}

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    // Every slice re-queries the active device, even on the same CPU thread.
    for (int ordinal : {0, 1, 63, 0}) {
        current = ordinal;
        calls = 0;
        int v3 = -1;
        const auto device = GrReadDevice::query(v3);
        CHECK(v3 == ordinal && calls == 1);
        for (int i = 0; i < 3; ++i) {
            int dev = -1;
            CHECK(device.get(dev) && dev == ordinal && calls == 1);
        }
    }
    // Failed and out-of-table reads cannot seed the following lookups.
    for (int bad : {-1, 64, 999}) {
        int dev = 0;
        calls = 0;
        current = bad;
        const auto device = GrReadDevice::query(dev);
        CHECK(dev == bad && calls == 1);
        current = 2;
        CHECK(device.get(dev) && dev == 2 && calls == 2);
    }
    int dev = 0;
    calls = 0;
    status = 1;
    const auto failed = GrReadDevice::query(dev);
    CHECK(!failed.get(dev) && calls == 2);
    status = cudaSuccess;
    current = 3;
    CHECK(failed.get(dev) && dev == 3 && calls == 3);
    CHECK(GrReadDevice{}.get(dev) && calls == 4);
    std::puts("fused_gr_device_test: PASS");
}
