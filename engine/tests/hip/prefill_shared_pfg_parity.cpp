#include "strata/prefill/gemm.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/shared_pfg.hpp"

#include "../../src/prefill/wmma_gemm.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {
using namespace strata::prefill::shared_pfg;
constexpr int Q8_0 = 8, WBytes = kFeatures * kInput / 32 * 34;
constexpr uint16_t kCanary = 0x63db, kRefLiveCanary = 0x7a37;

void check(bool ok, const char* message) {
    if (!ok) { std::fprintf(stderr, "shared S23 PFG parity: %s\n", message); std::exit(1); }
}
void hip_ok(hipError_t e) { check(e == hipSuccess, hipGetErrorString(e)); }

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { hip_ok(hipMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    ~Device() { (void) hipFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

void run(int t, int pad, int prio, hipStream_t stream, strata::prefill::Gemm& gemm) {
    const size_t nout = size_t(t) * kFeatures;
    std::vector<uint8_t> gate(WBytes), up(WBytes);
    uint32_t rng = 11962033u;
    auto next = [&]() { rng = 1664525u * rng + 1013904223u; return rng; };
    for (auto* image : {&gate, &up}) for (int b = 0; b < WBytes; b += 34) {
        const uint16_t scale = 0x1800u + (next() % 2048);
        (*image)[b] = scale & 255;
        (*image)[b + 1] = scale >> 8;
        for (int x = 2; x < 34; ++x) (*image)[b + x] = (next() >> 24);
    }
    std::vector<uint16_t> x(size_t(t) * kInput), h(nout + 32, kCanary), ref(nout + 32, kCanary);
    // A missing store on both sides must not look like bitwise equivalence.
    // The outer guard has the same expected untouched value on both sides.
    std::fill_n(ref.begin(), nout, kRefLiveCanary);
    for (auto& v : x) v = 0x3600u + (next() % 1536) + ((next() >> 16) & 0x8000u);
    std::fill_n(x.begin(), kInput, 0);                         // exact zero
    std::fill_n(x.begin() + kInput, kInput, 0x8000u);           // signed zero
    std::fill_n(x.begin() + 2 * kInput, kInput, 0x5f80u);       // large, saturating
    x[3 * kInput + 17] = 0x7e32u;                            // NaN stays NaN
    Device<uint8_t> wg(gate.size()), wu(up.size());
    Device<uint16_t> dx(x.size()), dh(h.size()), dref(ref.size());
    Device<float> g(nout), u(nout);
    hip_ok(hipMemcpy(wg.p, gate.data(), gate.size(), hipMemcpyHostToDevice));
    hip_ok(hipMemcpy(wu.p, up.data(), up.size(), hipMemcpyHostToDevice));
    hip_ok(hipMemcpy(dx.p, x.data(), x.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    hip_ok(hipMemcpy(dh.p, h.data(), h.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    hip_ok(hipMemcpy(dref.p, ref.data(), ref.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    setenv("STRATA_PF_PAD", pad ? "1" : "0", 1);
    setenv("STRATA_RDNA3_WMMA_SWIZZLE", prio ? "2" : "0", 1);
    check(!gemm.native_shared_pfg(dx.p, wg.p, wu.p, dh.p, 4095, kFeatures, kInput), "short shape accepted");
    check(!gemm.native_shared_pfg(dx.p, wg.p, wu.p, dh.p, t, kFeatures - 1, kInput), "wrong width accepted");
    setenv("STRATA_WMMA_GEMM_V2", "1", 1);
    check(!gemm.native_shared_pfg(dx.p, wg.p, wu.p, dh.p, t, kFeatures, kInput), "different baseline accepted");
    setenv("STRATA_WMMA_GEMM_V2", "0", 1);
    hip_ok(hipMemcpy(h.data(), dh.p, h.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    check(std::all_of(h.begin(), h.end(), [](uint16_t v) { return v == kCanary; }), "declined call wrote H");

    const auto expected_stride = weight_stride(pad);
    int64_t trial_stride = 0, gate_stride = 0, up_stride = 0;
    setenv("STRATA_PF_SHARED_PFG", "0", 1);
    check(!gemm.native_shared_pfg(dx.p, wg.p, wu.p, dh.p, t, kFeatures, kInput, &trial_stride) &&
          trial_stride == expected_stride, "matched control must be eligible but not launch the paired kernel");
    gemm.native(dx.p, Q8_0, wg.p, g.p, t, kFeatures, kInput, 0, 0.0f, 0, &gate_stride);
    gemm.native(dx.p, Q8_0, wu.p, u.p, t, kFeatures, kInput, 0, 0.0f, 0, &up_stride);
    check(gate_stride == expected_stride && up_stride == expected_stride, "control did not launch two stock PFG products");
    strata::prefill::swiglu_pair(g.p, u.p, dref.p, t, stream);
    setenv("STRATA_PF_SHARED_PFG", "1", 1);
    check(gemm.native_shared_pfg(dx.p, wg.p, wu.p, dh.p, t, kFeatures, kInput, &trial_stride) &&
          trial_stride == expected_stride, "candidate did not run at matched stride");
    hip_ok(hipStreamSynchronize(stream));
    hip_ok(hipMemcpy(ref.data(), dref.p, ref.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    hip_ok(hipMemcpy(h.data(), dh.p, h.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));
    const auto guard_intact = [nout](const std::vector<uint16_t>& output) {
        return std::all_of(output.begin() + nout, output.end(), [](uint16_t v) { return v == kCanary; });
    };
    check(guard_intact(ref) && guard_intact(h), "FP16 output guard overwritten");
    for (size_t i = 0; i < nout; ++i) {
        if (ref[i] == h[i]) continue;
        std::fprintf(stderr, "shared S23 PFG mismatch: %d rows, pad %d, prio %d, index %zu: %04x vs %04x\n",
                     t, pad, prio, i, (unsigned) h[i], (unsigned) ref[i]);
        std::exit(1);
    }
    std::printf("shared S23 PFG parity: %d rows, pad %d, prio %d: %zu exact values\n", t, pad, prio, nout);
}
}  // namespace

int main() {
    if (strata::core::kCompiledGeometry.n_ff != kFeatures || !strata_pf_shared_pfg_available()) return 77;
    // Pin one reference arithmetic implementation before constructing Gemm.
    setenv("STRATA_PF_SHARED_PFG", "1", 1);
    setenv("STRATA_PF_GEMM", "1", 1);
    setenv("STRATA_PF_SWITCH_MIN_T", "0", 1);
    setenv("STRATA_PF_W16_CACHE_MIB", "0", 1);
    setenv("STRATA_F16_RANGE", "0", 1);
    setenv("STRATA_DBG_NAN", "0", 1);
    setenv("STRATA_COLD_TRACE", "0", 1);
    hipStream_t stream{};
    hip_ok(hipStreamCreate(&stream));
    {
        strata::prefill::Gemm gemm;
        std::string err;
        const bool init = gemm.init(stream, 2 * kFeatures * weight_stride(true), err);
        check(init, err.c_str());
        for (int t : {4096, 4097, 8191, 8192})
            for (int pad : {0, 1}) run(t, pad, pad, stream, gemm);
    }
    hip_ok(hipStreamDestroy(stream));
}
