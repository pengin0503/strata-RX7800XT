// Copyright (c) 2027 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
// On a board: hipcc -x hip -std=c++20 --offload-arch=native -Iengine/src/kernels/hip tests/test_swift_w5_wave_collectives.hip -o /tmp/w5 && /tmp/w5
// Checks actual device collectives, not the separate host reference functions.
#include "swift_rdna3_asm_bf16_router_w5_gfx1101.hpp"
#include <cstdio>

namespace w5 = strata::kernels::swift_w5;
struct result { float sum, mx; uint32_t least, winner; };
__global__ void collect(result* out) {
    const uint32_t l = threadIdx.x;
    const float score = l == 19 || l == 27 ? 7.f : -1.f;
    float mx;
    uint32_t winner;
    w5::rdna3_wave32_dpp_argmax_tie_min_id(score, l, mx, winner);
    out[l] = {w5::rdna3_wave32_dpp_sum_f32(float(l + 1)), mx,
              w5::rdna3_wave32_dpp_min_u32(61 - l), winner};
}
int main() {
    int count = 0;
    auto e = hipGetDeviceCount(&count);
    if (e == hipErrorNoDevice || (e == hipSuccess && count == 0)) return 77;
    if (e != hipSuccess) { std::fprintf(stderr, "%s\n", hipGetErrorString(e)); return 1; }
    result* dev = nullptr;
    if (hipMalloc(&dev, 32 * sizeof(result)) != hipSuccess) return 1;
    collect<<<1,32>>>(dev);
    result out[32]{};
    const auto launch = hipGetLastError();
    const auto copy = hipMemcpy(out, dev, sizeof(out), hipMemcpyDeviceToHost);
    const auto release = hipFree(dev);
    if (launch != hipSuccess || copy != hipSuccess || release != hipSuccess) return 1;
    for (unsigned lane = 0; lane < 32; ++lane) {
        const auto v = out[lane];
        if (v.sum != 528.f || v.mx != 7.f || v.least != 30 || v.winner != 19) {
            std::fprintf(stderr, "lane %u: %g %g %u %u\n", lane, v.sum, v.mx, v.least, v.winner);
            return 1;
        }
    }
    return 0;
}
