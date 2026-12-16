// Device parity: two stock BF16 MMVFs vs the mixed-stride index grid;
// one stock MMVF vs the 256-row tile. Different poison detects missed writes.
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(hipError_t result) {
    if (result != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(result));
        std::exit(2);
    }
}

template<class T>
struct Device {
    T* ptr = nullptr;
    explicit Device(size_t n) { check(hipMalloc(&ptr, n * sizeof(T))); }
    ~Device() { check(hipFree(ptr)); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

void flag(const char* name, bool enabled) {
    if (setenv(name, enabled ? "1" : "0", 1)) std::exit(2);
}

bool run(hipStream_t stream, int nt, bool index) {
    using namespace strata::kernels;
    const int n = index ? 128 : 256, q = index ? 512 : 0;
    const char* option = index ? "STRATA_MMVF_INDEX_KQ" : "STRATA_MMVF_TILE2";
    // One guard on each side of each logical output.
    const int qoff = nt*n + 3, total = nt*(n+q) + 4;
    std::mt19937 rng(118);
    std::vector<float> x(2048 * nt);
    std::vector<uint16_t> w(2048 * (n+q));
    for (auto& v : x) v = float(int(rng()%20001)-10000) / 5300.f;
    for (auto& v : w) v = uint16_t((rng() & 0x8000) | (0x3a00 + rng()%3072));
    Device<float> dx(x.size()), ref(total), got(total);
    Device<uint16_t> dw(w.size());
    check(hipMemcpy(dx.ptr, x.data(), x.size()*sizeof(float), hipMemcpyHostToDevice));
    check(hipMemcpy(dw.ptr, w.data(), w.size()*sizeof(uint16_t), hipMemcpyHostToDevice));
    check(hipMemsetAsync(ref.ptr, 0xcc, total*4, stream));
    check(hipMemsetAsync(got.ptr, 0xdd, total*4, stream));

    const auto attempt = [&](int tokens) {
        return bf16_gemv_fp32_mmvf_tile2(dx.ptr, dw.ptr, got.ptr+1, index ? dw.ptr + 2048*n : nullptr,
                                         index ? got.ptr+qoff : nullptr, 2048, n, q, tokens, stream);
    };
    flag(option, false);
    if (attempt(nt)) std::exit(3);
    bf16_gemv_fp32_mmvf_multi(dx.ptr, 2048, dw.ptr, ref.ptr+1, n, 2048, n, nt, stream);
    if (index) bf16_gemv_fp32_mmvf_multi(dx.ptr, 2048, dw.ptr + 2048*n, ref.ptr+qoff, q, 2048, q, nt, stream);
    flag(option, true);
    if (attempt(2)) std::exit(3);
    for (auto other : {"STRATA_MMVF_ROWS", "STRATA_MMVF_WAVE", "STRATA_MMVF_CHECK"}) {
        flag(other, true);
        if (attempt(nt)) std::exit(3);
        flag(other, false);
    }
    if (!attempt(nt)) std::exit(3);
    check(hipStreamSynchronize(stream));
    std::vector<uint32_t> a(total), b(total);
    check(hipMemcpy(a.data(), ref.ptr, total*4, hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(), got.ptr, total*4, hipMemcpyDeviceToHost));
    for (int i = 0; i < total; ++i) {
        const bool guard = i == 0 || i == qoff-2 || i == qoff-1 || i == total-1;
        if (guard ? (a[i] != 0xccccccccu || b[i] != 0xddddddddu) : a[i] != b[i]) {
            std::fprintf(stderr, "tile2 T=%d index=%d i=%d ref=%08x got=%08x\n", nt, index, i, a[i], b[i]);
            return false;
        }
    }
    flag(option, false);
    return true;
}
} // namespace

int main() {
    int devices = 0;
    const auto e = hipGetDeviceCount(&devices);
    if (e == hipErrorNoDevice || (e == hipSuccess && !devices)) return 77;
    check(e);
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, 0));
    if (p.warpSize != 32 || !strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) return 77;
    for (auto name : {"STRATA_MMVF_ROWS", "STRATA_MMVF_WAVE", "STRATA_MMVF_CHECK",
                      "STRATA_MMVF_TILE2", "STRATA_MMVF_INDEX_KQ"}) flag(name, false);
    hipStream_t stream;
    check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    bool ok = true;
    for (int nt : {1, 3}) for (bool index : {false, true}) ok &= run(stream, nt, index);
    check(hipStreamDestroy(stream));
    return ok ? 0 : 1;
}
