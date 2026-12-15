#include <hip/hip_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/h11p_act_stage.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
constexpr int kRows = 128, kStride = 9, kPitch = kRows * kStride;
constexpr uint32_t kCanary = 0x7f91a560u;
constexpr int kCases = 2 * 2 * 3 * 8;  // widths, source mappings, stage windows, row tails

__host__ __device__ constexpr int width(int b) { return ((b / 48) & 1) ? 2048 : 512; }
__host__ __device__ constexpr int source(int row, int b) { return ((b / 24) & 1) ? (row * 43 % 128) / 2 : row; }
__host__ __device__ constexpr int stage(int b) { return ((b / 8) % 3 == 2) ? width(b) / 64 - 1 : (b / 8) % 3; }
__host__ __device__ constexpr int rows(int b) {
    switch (b % 8) {
        case 0: return 1;
        case 1: return 15;
        case 2: return 16;
        case 3: return 17;
        case 4: return 63;
        case 5: return 65;
        case 6: return 127;
        default: return 128;
    }
}

__global__ void check_stages(const uint4* input, uint4* output) {
    __shared__ __align__(16) uint4 lds[kPitch];
    const int tid = threadIdx.x, b = blockIdx.x;
    for (int i = tid; i < kPitch; i += blockDim.x) lds[i] = make_uint4(kCanary, kCanary, kCanary, kCanary);
    __syncthreads();
    if ((tid / 32) * 16 < rows(b)) {
        const int r = min(tid / 2, rows(b) - 1);
        const int half = (tid & 1) * 4;
        strata::prefill::h11p_copy_b_stage(
            lds + (tid / 2) * kStride + half, input + source(r, b) * width(b) / 8 + half, stage(b));
    }
    __syncthreads();
    for (int i = tid; i < kPitch; i += blockDim.x) output[b * kPitch + i] = lds[i];
}

void ok(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "h11p B staging parity: %s\n", hipGetErrorString(e));
    std::exit(1);
}
}

int main() {
    int ndev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0 ||
        hipGetDeviceProperties(&prop, 0) != hipSuccess || prop.warpSize != 32 ||
        !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    std::vector<uint4> input(kRows * 2048 / 8), output(kCases * kPitch);
    uint32_t x = 839u;
    auto next = [&]() { x = x * 1664525u + 1013904223u; return x; };
    for (auto& v : input) v = {next(), next(), next(), next()};
    uint4 *d_in = nullptr, *d_out = nullptr;
    ok(hipMalloc(reinterpret_cast<void**>(&d_in), input.size() * sizeof(uint4)));
    ok(hipMalloc(reinterpret_cast<void**>(&d_out), output.size() * sizeof(uint4)));
    ok(hipMemcpy(d_in, input.data(), input.size() * sizeof(uint4), hipMemcpyHostToDevice));
    check_stages<<<kCases, 256>>>(d_in, d_out);
    ok(hipGetLastError());
    ok(hipMemcpy(output.data(), d_out, output.size() * sizeof(uint4), hipMemcpyDeviceToHost));
    ok(hipFree(d_out));
    ok(hipFree(d_in));
    const uint4 canary{kCanary, kCanary, kCanary, kCanary};
    for (int b = 0; b < kCases; ++b) for (int i = 0; i < kPitch; ++i) {
        const int r = i / kStride, j = i % kStride;
        const uint4 v = output[b * kPitch + i];
        const uint4 want = j < 8 && r / 16 * 16 < rows(b)
            ? input[source(std::min(r, rows(b) - 1), b) * width(b) / 8 + stage(b) * 8 + j] : canary;
        if (v.x != want.x || v.y != want.y || v.z != want.z || v.w != want.w) {
            std::fprintf(stderr, "h11p B staging mismatch: block %d, offset %d\n", b, i);
            return 1;
        }
    }
    std::printf("%d exact gfx1101 h11p staging tile fixtures passed\n", kCases);
}
