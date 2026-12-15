// Exact gfx1101 native Q6 W32 head output, with full and partial workgroups.
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q6_head_dpp.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <random>
#include <string_view>
#include <vector>

static void check(bool pass, const char* msg) {
    if (!pass) { std::fprintf(stderr, "Q6 DPP: %s\n", msg); std::exit(1); }
}
static void ck(hipError_t e) { check(e == hipSuccess, hipGetErrorString(e)); }
template<class T> struct Device {
    T* p = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(hipMalloc(&p, n * sizeof(T))); }
    Device(const Device&) = delete;
    ~Device() { (void) hipFree(p); }
    void upload(const std::vector<T>& src) { ck(hipMemcpy(p, src.data(), n * sizeof(T), hipMemcpyHostToDevice)); }
    void read(std::vector<T>& dst) { ck(hipMemcpy(dst.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); }
};

int main(int argc, const char* const* argv) {
    using namespace strata::kernels;
    const bool route = argc == 2 && std::string_view(argv[1]) == "--route";
    check(argc == 1 || route, "usage: q6_head_dpp_parity [--route]");
    int count = 0;
    const auto ec = hipGetDeviceCount(&count);
    if (ec == hipErrorNoDevice || (ec == hipSuccess && count == 0)) return 77;
    ck(ec);
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101") || prop.warpSize != 32) return 77;
    check(setenv("STRATA_RDNA3_Q6K_HEAD_W32", "1", 1) == 0 &&
          setenv("STRATA_RDNA3_Q6K_HEAD_DPP", route ? "1" : "0", 1) == 0 &&
          setenv("STRATA_RDNA3_NT_MOE_LOAD", "1", 1) == 0 &&
          setenv("STRATA_DISPATCH_STATS", "1", 1) == 0, "set up A/B before any cached configuration");
    unsetenv("STRATA_DISPATCH_REPORT");

    constexpr int n_in = q6_head_dpp::kIn, n_out = q6_head_dpp::kMinRows + 3, row_bytes = 8 * 210;
    std::mt19937 rng(0xb1301101);
    std::vector<uint8_t> weights(static_cast<size_t>(n_out) * row_bytes), x(64 * 36);
    for (auto& b : weights) b = static_cast<uint8_t>(rng());
    constexpr uint16_t scales[]{0x3800, 0xb9c0, 0x0000, 0x8000, 0x0001, 0x8001,
                                 0x0400, 0x7bff, 0x7c00, 0xfc00, 0x7e00};
    for (size_t i = 0; i < weights.size() / 210; ++i) {
        // Abundant finite logits beside explicit signed zero, subnormal,
        // infinity and NaN rows. Integer QL/QH/sc vary independently.
        const uint16_t scale = scales[i % 1024 < 8 ? i % std::size(scales) : i % 8];
        std::memcpy(weights.data() + i * 210 + 208, &scale, sizeof(scale));
    }
    Device<uint8_t> w(weights.size()), ax(x.size());
    Device<float> control(n_out), candidate(n_out);
    w.upload(weights);
    std::vector<uint8_t>().swap(weights);
    std::vector<float> lhs(n_out), rhs(n_out);
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

    check(!rdna_q6_head_dpp_mmvq(w.p, ax.p, candidate.p, n_in, n_out, 2, stream) &&
          !rdna_q6_head_dpp_mmvq(w.p + 2, ax.p, candidate.p, n_in, n_out, 1, stream) &&
          !rdna_q6_head_dpp_mmvq(w.p, ax.p, candidate.p, n_in, n_out - 4, 1, stream),
          "unsafe shape or alignment must fall back before launch");

    auto stock = [&] {
        native_q6_k_mmvq(w.p, ax.p, control.p, n_in, n_out, 1, stream);
        ck(hipGetLastError());
    };
    auto dpp = [&] {
        check(rdna_q6_head_dpp_mmvq(w.p, ax.p, candidate.p, n_in, n_out, 1, stream), "DPP kernel not launched");
        ck(hipGetLastError());
    };
    const auto mark = [] { return strata::dispatch::Stats::get().json().find("\"cat\": 4, \"var\": 43, \"type\": 14") !=
                                  std::string::npos; };
    auto cmp = [&] {
        control.read(lhs); candidate.read(rhs);
        size_t finite = 0, nonfinite = 0;
        for (size_t i = 0; i < lhs.size(); ++i) {
            if (std::memcmp(&lhs[i], &rhs[i], sizeof(float)) != 0 && !(std::isnan(lhs[i]) && std::isnan(rhs[i]))) {
                std::fprintf(stderr, "Q6 DPP mismatch at row %zu: %.9g != %.9g\n", i, lhs[i], rhs[i]);
                std::exit(1);
            }
            if (std::isfinite(lhs[i])) ++finite;
            else ++nonfinite;
        }
        check(finite > lhs.size() / 2 && nonfinite > 0, "fixture did not cover finite and nonfinite rows");
    };
    auto load_input = [&] {
        for (auto& b : x) b = static_cast<uint8_t>(rng());
        for (size_t i = 0; i < x.size() / 36; ++i) {  // Q8_1 half2(d,sum), then qs[32]
            const uint16_t scale = scales[i % 8], sum = 0;
            std::memcpy(x.data() + i * 36, &scale, sizeof(scale));
            std::memcpy(x.data() + i * 36 + 2, &sum, sizeof(sum));
        }
        ax.upload(x);
    };
    load_input();
    stock();
    check(mark() == route, "option did not select the intended production kernel");
    dpp();
    ck(hipStreamSynchronize(stream));
    cmp();
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    stock(); dpp();
    ck(hipStreamEndCapture(stream, &graph));
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
        load_input();
        ck(hipGraphLaunch(exec, stream));
        ck(hipStreamSynchronize(stream));
        cmp();
    }
    ck(hipGraphExecDestroy(exec));
    ck(hipGraphDestroy(graph));
    ck(hipStreamDestroy(stream));
    std::printf("Q6 DPP %s: %d rows, eager and two different graph replays\n", route ? "routing" : "bitwise parity", n_out);
}
