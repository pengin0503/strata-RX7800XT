// Exact gfx1101 native Q6 W32 head output, with full and partial workgroups.
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q6_head_dpp.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#include "strata/kernels/swift_q6_pack.hpp"
#include "../../tests/head_fixture.hpp"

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

// Evaluate the real raw v1 head and guarded argmax beside their compact
// alternative. Compare every local winner, not just the final token.
static int reduce_parity() {
    using namespace strata::kernels;
    namespace q = q6_head_reduce;
    constexpr int n = q::vocab, row = (q::width / 256) * 210;
    const auto layout = q::layout(std::getenv("STRATA_Q6_HEAD_REDUCE_LAYOUT"));
    const int jobs = n / layout.rows_per_wave;
    check(setenv("STRATA_DISPATCH_STATS", "1", 1) == 0, "record actual layout");
    unsetenv("STRATA_DISPATCH_REPORT");
    for (const char* key : {"STRATA_RDNA_Q6K", "STRATA_RDNA3_NT_MOE_LOAD", "STRATA_VERIFY_FUSED_GUARD"})
        check(setenv(key, "1", 1) == 0, "enable raw V1 control");
    for (const char* key : {"STRATA_RDNA3_Q6K_HEAD_W32", "STRATA_RDNA3_Q6K_HEAD_DPP", "STRATA_RDNA_Q6K_V2",
                            "STRATA_Q6_PACKED", "STRATA_RDNA3_Q6K_HEAD_WIDE"})
        check(setenv(key, "0", 1) == 0, "disable alternate control");
    check(setenv("STRATA_DENSE_I8_TC_MIN_T", "9", 1) == 0, "pin tensor-core threshold");
    std::mt19937 rng(0x4811101);
    std::vector<uint8_t> weights(size_t(n) * row), x(q::width / 32 * 36);
    for (auto& v : weights) v = uint8_t(rng());
    for (size_t i = 208; i < weights.size(); i += 210) {
        const uint16_t d = uint16_t((rng() & 0x83ff) | 0x3400);
        std::memcpy(weights.data() + i, &d, 2);
    }
    Device<uint8_t> w(weights.size()), ax(x.size()), arg(argmax_rows_scratch_bytes(1));
    w.upload(weights);
    std::vector<uint8_t>().swap(weights);
    Device<float> logits(n), scratch(n);
    Device<int32_t> ids(2);
    Device<uint32_t> bad(2 * kNonfiniteBlocks);
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    ck(hipMemsetAsync(arg.p, 0, arg.n, stream));
    ck(hipStreamSynchronize(stream));
    check(!try_q6_head_reduce(w.p + 2, ax.p, scratch.p, q::width, n, 1, ids.p, bad.p, stream) &&
          !try_q6_head_reduce(w.p, ax.p, scratch.p, q::width, n, 1, ids.p, nullptr, stream) &&
          !try_q6_head_reduce(w.p, ax.p, scratch.p, q::width, n, 2, ids.p, bad.p, stream),
          "unsupported inputs must not launch");

    hipGraph_t graph{};
    hipGraphExec_t exec{};
    ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    native_mmvq(14, w.p, ax.p, logits.p, q::width, n, 1, stream);
    check(try_guarded_argmax_rows(logits.p, 1, n, arg.p, ids.p, bad.p, stream), "missing stock guard");
    check(try_q6_head_reduce(w.p, ax.p, scratch.p, q::width, n, 1, ids.p + 1,
                              bad.p + kNonfiniteBlocks, stream), "missing reduced route");
    ck(hipStreamEndCapture(stream, &graph));
    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    char key[128];
    std::snprintf(key, sizeof(key), "\"cat\": 4, \"var\": %d, \"type\": 14, \"ncols\": 1",
                  layout.mode ? 57 + layout.mode : 55);
    check(strata::dispatch::Stats::get().json().find(key) != std::string::npos, "reducer layout missing");
    std::vector<float> ref(n), partial(n);
    std::vector<int32_t> picks(ids.n);
    std::vector<uint32_t> flags(bad.n);
    for (int pass = 0; pass < 5; ++pass) {
        for (auto& v : x) v = uint8_t(rng());
        for (size_t i = 0; i < x.size(); i += 36) {
            const uint16_t d = pass == 2 ? 0x7e00 : pass == 3 ? 0 : uint16_t((rng() & 0x83ff) | 0x3000);
            std::memcpy(x.data() + i, &d, 2);
        }
        ax.upload(x);
        // Dirty only one stripe, then restore it without rebuilding the graph.
        const uint16_t d = pass == 1 ? 0x7e00 : 0x3800;
        ck(hipMemcpy(w.p + size_t(n / 2 - 1) * row + 208, &d, 2, hipMemcpyHostToDevice));
        ck(hipMemsetAsync(scratch.p, 0x5a, n * sizeof(float), stream));
        ck(hipMemsetAsync(ids.p, 0xff, ids.n * sizeof(int32_t), stream));
        ck(hipMemsetAsync(bad.p, 0xff, bad.n * sizeof(uint32_t), stream));
        ck(hipGraphLaunch(exec, stream));
        ck(hipStreamSynchronize(stream));
        logits.read(ref); scratch.read(partial); ids.read(picks); bad.read(flags);
        const auto cpu = head_fixture::reference(ref.data(), n);
        check(picks[0] == cpu.id && picks[1] == cpu.id, "winner");
        for (int i = 0; i < kNonfiniteBlocks; ++i) {
            check(cpu.flags[i] == uint32_t(pass == 2 || (pass == 1 && i == 7)), "fixture nonfinite coverage");
            check(flags[i] == cpu.flags[i] && flags[i + kNonfiniteBlocks] == cpu.flags[i], "guard");
        }
        for (int b = 0; b < jobs; ++b) {
            float best = -std::numeric_limits<float>::infinity();
            int id = n;
            bool dirty = false;
            for (int i = b * layout.rows_per_wave; i < (b + 1) * layout.rows_per_wave; ++i) {
                dirty |= !std::isfinite(ref[i]);
                if (ref[i] > best) { best = ref[i]; id = i; }
            }
            q::Pick got{};
            std::memcpy(&got, partial.data() + 2 * b, sizeof(got));
            check(got.encoded == (dirty ? ~id : id) && !std::memcmp(&got.score, &best, sizeof(float)), "partial");
        }
        for (int i = 2 * jobs; i < n; ++i) {
            uint32_t bits;
            std::memcpy(&bits, &partial[i], 4);
            check(bits == 0x5a5a5a5a, "scratch overrun");
        }
    }
    ck(hipGraphExecDestroy(exec));
    ck(hipGraphDestroy(graph));
    ck(hipStreamDestroy(stream));
    std::puts("Q6 reduced head: 5 graph replays, every partial, pick and guard matched");
    return 0;
}

// Exercise the real v1 entry point, not a standalone layout simulation.
// 95,324 draft rows include a partial last workgroup for both job sizes.
static int wide_parity() {
    using namespace strata::kernels;
    constexpr int n = 95324, width = 2048;
    for (const char* key : {"STRATA_RDNA_Q6K", "STRATA_RDNA3_NT_MOE_LOAD", "STRATA_DISPATCH_STATS"})
        check(setenv(key, "1", 1) == 0, "select raw V1");
    for (const char* key : {"STRATA_RDNA3_Q6K_HEAD_W32", "STRATA_RDNA_Q6K_V2", "STRATA_Q6_PACKED"})
        check(setenv(key, "0", 1) == 0, "exclude other kernels");
    unsetenv("STRATA_DISPATCH_REPORT");
    std::mt19937 rng(0x62001101);
    std::vector<uint8_t> weights(size_t(n) * 8 * 210), x(3 * 64 * 36);
    for (auto& b : weights) b = uint8_t(rng());
    for (size_t i = 208; i < weights.size(); i += 210) {
        const uint16_t d = uint16_t((rng() & 0x83ff) | 0x3400);
        std::memcpy(weights.data() + i, &d, 2);
    }
    Device<uint8_t> w(weights.size()), ax(x.size());
    w.upload(weights);
    std::vector<uint8_t>().swap(weights);
    Device<float> control(n * 3), candidate(n * 3);
    std::vector<float> ref(n * 3), trial(n * 3);
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int t = 1; t <= 3; ++t) {
        for (auto& b : x) b = uint8_t(rng());
        for (size_t i = 0; i < x.size(); i += 36) {
            const uint16_t d = uint16_t((rng() & 0x83ff) | 0x3000);
            std::memcpy(x.data() + i, &d, 2);
        }
        ax.upload(x);
        for (const char* mode : {"0", "1", "2"}) {
            check(setenv("STRATA_RDNA3_Q6K_HEAD_WIDE", mode, 1) == 0, "select full-logit reader");
            auto& dst = *mode == '0' ? control : candidate;
            ck(hipMemsetAsync(dst.p, 0xff, dst.n * sizeof(float), stream));
            q6_head_reduce::WideRoute route{};
            {
                q6_head_reduce::ObserveWideRoute observe(&route);
                native_q6_k_mmvq(w.p, ax.p, dst.p, width, n, t, stream);
            }
            ck(hipStreamSynchronize(stream));
            check(unsigned(route) == unsigned(*mode - '0' + 1), "actual wide/reference dispatch");
            if (*mode == '0') {
                control.read(ref);
                for (int i = 0; i < n * t; ++i) check(std::isfinite(ref[i]), "missing baseline logit");
                continue;
            }
            char key[128];
            std::snprintf(key, sizeof(key), "\"cat\": 4, \"var\": %d, \"type\": 14, \"ncols\": %d", 55 + *mode - '0', t);
            check(strata::dispatch::Stats::get().json().find(key) != std::string::npos, "wide dispatch missing");
            candidate.read(trial);
            check(!std::memcmp(ref.data(), trial.data(), trial.size() * sizeof(float)), "wide logits or tail");
        }
    }
    ck(hipStreamDestroy(stream));
    std::puts("Q6 wide head: all logits and tail guards matched raw v1, T=1..3");
    return 0;
}

// Compare production row packing and dispatch to the existing exact
// global-plane route, not to the different raw RDNA accumulation tree.
static int row_pack_parity() {
    using namespace strata::kernels;
    namespace p = swift_q6_pack;
    constexpr size_t bytes = size_t(p::vocab) * p::row_bytes;
    constexpr int cols = kVerifyMaxT;
    std::vector<uint8_t> weights(bytes), x(cols * 64 * 36);
    std::mt19937 rng(0x354211);
    for (auto& v : weights) v = uint8_t(rng());
    for (size_t i = 208; i < bytes; i += 210) {
        // finite incl negative scales, signed zero and subnormals.
        constexpr uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x3800, 0xbc00, 0x7bff, 0xfbff};
        const uint16_t d = scales[rng() & 7];
        std::memcpy(weights.data() + i, &d, 2);
    }
    for (auto& v : x) v = uint8_t(rng());
    for (size_t i = 0; i < x.size(); i += 36) {
        const uint16_t d = uint16_t((rng() & 0x83ff) | 0x3000);
        std::memcpy(x.data() + i, &d, 2);
    }
    Device<uint8_t> w(bytes + 1024), q(x.size());
    Device<float> out(size_t(p::vocab) * cols);
    std::vector<float> ref(out.n), actual(out.n);
    const std::vector<int> counts{1, 2, 3, 6, cols};
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    ck(hipMemcpy(w.p, weights.data(), bytes, hipMemcpyHostToDevice));
    q.upload(x);
    check(native_swift_q6_pack_rows(w.p + 2, p::width, p::vocab) == SwiftQ6Pack::Unavailable &&
          native_swift_q6_pack_rows(w.p, p::width, 95324) == SwiftQ6Pack::Unavailable, "unsupported pack must not launch");
    check(native_q6_k_pack_in_place(w.p, p::width, p::vocab, "global layout fixture"), "global pack failed");
    std::vector<std::vector<float>> refs;
    for (int n : counts) {
        native_q6_k_mmvq(w.p, q.p, out.p, p::width, p::vocab, n, stream);
        ck(hipStreamSynchronize(stream));
        out.read(ref);
        refs.emplace_back(ref.begin(), ref.begin() + size_t(n) * p::vocab);
    }
    native_q6_k_unpack(w.p);
    ck(hipMemcpy(w.p, weights.data(), bytes, hipMemcpyHostToDevice));
    const char* cache = std::getenv("STRATA_SWIFT_Q6_PACK_ACT_CACHE");
    check(native_swift_q6_pack_rows(w.p, p::width, p::vocab, cache && !std::strcmp(cache, "1")) ==
          SwiftQ6Pack::Ready, "row pack failed");
    check(native_swift_q6_pack_rows(w.p, p::width, p::vocab) == SwiftQ6Pack::Ready, "row pack should be idempotent");
    for (size_t i = 0; i < counts.size(); ++i) {
        int n = counts[i];
        // The interleaved API is allowed after packing, but must route to
        // the ordinary packed consumer without ever reading the IL image.
        native_mmvq_il(14, w.p, q.p, nullptr, out.p, p::width, p::vocab, n, stream);
        ck(hipStreamSynchronize(stream));
        out.read(actual);
        check(std::memcmp(actual.data(), refs[i].data(), refs[i].size() * sizeof(float)) == 0,
              "row packing changed a packed output");
    }
    native_q6_k_unpack(w.p);
    ck(hipStreamDestroy(stream));
    std::puts("Swift Q6 row-pack: full 248320 vocab, five widths, packed projection bits matched");
    return 0;
}

int main(int argc, const char* const* argv) {
    using namespace strata::kernels;
    const bool route = argc == 2 && std::string_view(argv[1]) == "--route";
    const bool reduce = argc == 2 && std::string_view(argv[1]) == "--reduce";
    const bool wide = argc == 2 && std::string_view(argv[1]) == "--wide";
    const bool row_pack = argc == 2 && std::string_view(argv[1]) == "--row-pack";
    check(argc == 1 || route || reduce || wide || row_pack, "usage: q6_head_dpp_parity [--route|--reduce|--wide|--row-pack]");
    int count = 0;
    const auto ec = hipGetDeviceCount(&count);
    if (ec == hipErrorNoDevice || (ec == hipSuccess && count == 0)) return 77;
    ck(ec);
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101") || prop.warpSize != 32) return 77;
    if (reduce) return reduce_parity();
    if (wide) return wide_parity();
    if (row_pack) return row_pack_parity();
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
