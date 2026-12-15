// Exact resident-FP16 HC Up versus canonical BF16 through the real RDNA
// verifier reader. Synthetic, gfx1101 only; exit 77 means no evidence.
#include "strata/core/geometry.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/hc_fp16.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;
static void ck(hipError_t e) {
    if (e == hipSuccess) return;
    std::fprintf(stderr, "HC FP16: %s\n", hipGetErrorString(e));
    std::exit(1);
}
template<class T> struct Device {
    T* ptr = nullptr;
    size_t n;
    explicit Device(size_t count) : n(count) { ck(hipMalloc(&ptr, n * sizeof(T))); }
    ~Device() { ck(hipFree(ptr)); }
    Device(Device const&) = delete;
    void upload(const std::vector<T>& v) {
        if (v.size() != n) std::abort();
        ck(hipMemcpy(ptr, v.data(), n * sizeof(T), hipMemcpyHostToDevice));
    }
    void append(std::vector<unsigned char>& bytes) {
        const auto prev = bytes.size();
        bytes.resize(prev + n * sizeof(T));
        ck(hipMemcpy(bytes.data() + prev, ptr, n * sizeof(T), hipMemcpyDeviceToHost));
    }
};
int main(int argc, char** argv) {
    const bool paired_down = argc == 2 && std::strcmp(argv[1], "--down-pair") == 0;
    const bool paired_up = argc == 2 && std::strcmp(argv[1], "--up-pair") == 0;
    if (argc > 1 && !paired_down && !paired_up) return 1;
    if (setenv("STRATA_RDNA_GR_UP_PAIR", "0", 1) || setenv("STRATA_RDNA_GR_DOWN_PAIR", "0", 1) ||
        setenv("STRATA_QFUSE_HC_LOCAL", "1", 1)) return 1;
    int gpus = 0;
    const auto ec = hipGetDeviceCount(&gpus);
    if (ec == hipErrorNoDevice || (ec == hipSuccess && gpus == 0)) return 77;
    ck(ec);
    hipDeviceProp_t prop{};
    ck(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    if (!rdna_gr_up_fp16_supported()) {
        std::fprintf(stderr, "HC FP16: the test requires STRATA_GR_RDNA=1\n");
        return 1;
    }
    constexpr auto geometry = strata::core::kCompiledGeometry;
    if (paired_down || paired_up) {
        if (geometry.n_embd != 2048 || geometry.hc != 4 || geometry.hc_lr != 256) return 77;
        if (setenv("STRATA_RDNA_GR_DOWN_RW", "2", 1) != 0 || setenv("STRATA_DISPATCH_STATS", "1", 1) != 0)
            return 1;
        unsetenv("STRATA_DISPATCH_REPORT");
    }
    const auto pair_dispatches = [paired_up](int rows) {
        const auto j = strata::dispatch::Stats::get().json();
        const auto key = paired_up ?
            j.find("\"cat\": 3, \"var\": 45, \"type\": 1, \"ncols\": " + std::to_string(rows) +
                   ", \"n_in\": 256, \"n_out\": 8192") :
            j.find("\"cat\": 3, \"var\": 44, \"type\": 1, \"ncols\": 1, \"n_in\": 8192, \"n_out\": 256");
        if (key == std::string::npos) return 0ull;
        const auto count = j.find("\"n\": ", key);
        if (count == std::string::npos) std::abort();
        return std::strtoull(j.c_str() + count + 5, nullptr, 10);
    };
    constexpr int N = int(geometry.n_embd), HC = int(geometry.hc), LR = int(geometry.hc_lr),
                  D = N * HC, TM = kFusedGrMaxT, QB = N / 32 * 36;
    std::mt19937 rng(0x1101);
    auto activations = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = float(int(rng() & 8191) - 4096) / 4096.f;
        return v;
    };
    auto weights = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (auto& w : v) w = uint16_t((rng() & 0x807f) | ((110 + rng() % 11) << 7));
        return v;
    };
    const auto hr = activations(TM * D), hb = activations(TM * N), hi = activations(TM * HC);
    auto hn = activations(D);
    for (auto& v : hn) v += 1.0f;
    const auto wd = weights(D * LR), wi = weights(D * HC);
    auto wu = weights(D * LR);
    wu[0] = 0x0000; wu[1] = 0x8000; wu[2] = 0x3380; wu[3] = 0xb380;  // ±0 and ±min half subnormal
    auto hw = wu;
    if (!hc_fp16::convert_matrix(hw.data(), hw.size())) std::abort();
    Device<float> R(hr.size()), bo(hb.size()), inj(hi.size()), norm(hn.size()), scratch(D * TM),
                  lo(LR * TM), rs(HC * TM), io(HC * TM), mix(N * TM + 1);
    Device<uint16_t> down(wd.size()), up(wu.size()), inject(wi.size()), packed(hw.size()), converted(hw.size());
    Device<uint8_t> quant(QB * TM), native(QB * TM);
    Device<unsigned> qcnt(N / 32);
    bo.upload(hb); inj.upload(hi); norm.upload(hn);
    down.upload(wd); up.upload(wu); inject.upload(wi); packed.upload(hw);
    hipStream_t stream{};
    ck(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    hc_exact_fp16_to_bf16(packed.ptr, converted.ptr, hw.size(), stream);
    ck(hipStreamSynchronize(stream));
    std::vector<unsigned char> reverted;
    converted.append(reverted);
    if (std::memcmp(reverted.data(), wu.data(), wu.size() * sizeof(uint16_t))) {
        std::fprintf(stderr, "HC FP16: the prefill view did not recover BF16 bytes\n");
        return 1;
    }
    for (int rows : {1, 2, 3, TM}) for (bool apply : {false, true}) for (bool use_inject : {false,true})
        for (bool paired_f16 : {false, true}) for (int mode : {0, 1, 2, 3}) {
            if (!paired_up && (paired_f16 || mode > 1)) continue;
            // No output; ordinary counters; reversed MTP destinations;
            // counter-free with mixed misaligned for a float4 load.
            const bool use_q8 = mode != 0, counter = mode == 1;
            const auto slot = [=](int t) { return mode == 2 ? rows - 1 - t : t; };
            float* const mixed = mix.ptr + (mode == 3 ? 1 : 0);
            std::vector<unsigned char> oracle;
            for (bool variant : {false,true}) {
                const bool f16 = paired_up ? paired_f16 : variant && !paired_down;
                if (paired_down &&
                    setenv("STRATA_RDNA_GR_DOWN_PAIR", variant ? "1" : "0", 1) != 0) return 1;
                if (paired_up &&
                    setenv("STRATA_RDNA_GR_UP_PAIR", variant ? "1" : "0", 1) != 0) return 1;
                const auto before = paired_down || paired_up ? pair_dispatches(rows) : 0;
                R.upload(hr);
                if (paired_down) ck(hipMemsetAsync(scratch.ptr, 0xa5, scratch.n * sizeof(float), stream));
                ck(hipMemsetAsync(lo.ptr, 0xa5, lo.n * sizeof(float), stream));
                ck(hipMemsetAsync(rs.ptr, 0xa5, rs.n * sizeof(float), stream));
                ck(hipMemsetAsync(io.ptr, 0xa5, io.n * sizeof(float), stream));
                ck(hipMemsetAsync(mix.ptr, 0xa5, mix.n * sizeof(float), stream));
                ck(hipMemsetAsync(quant.ptr, 0xa5, quant.n, stream));
                ck(hipMemsetAsync(qcnt.ptr, 0, qcnt.n * sizeof(unsigned), stream));
                FusedGrArgs a[TM];
                for (int t = 0; t < rows; ++t) {
                    a[t].R = a[t].R_out = R.ptr + t * D; a[t].apply = apply;
                    a[t].bo_prev = bo.ptr + t * N; a[t].inj_prev = inj.ptr + t * HC;
                    a[t].w_norm = norm.ptr; a[t].w_down = down.ptr;
                    a[t].w_up = f16 ? packed.ptr : up.ptr; a[t].up_fp16 = f16;
                    a[t].w_inject = use_inject ? inject.ptr : nullptr;
                    a[t].lo = lo.ptr + t * LR; a[t].rs = rs.ptr + t * HC; a[t].inject_out = io.ptr + t * HC;
                    a[t].mixed = mixed + t * N;
                    if (use_q8) { a[t].q8_mixed = quant.ptr + slot(t) * QB; a[t].q8_cnt = counter ? qcnt.ptr : nullptr; }
                }
                // Both comparisons include a real captured and replayed
                // command, following the executable path under test.
                const bool capture = (paired_up || rows == (paired_down ? 1 : 3)) && use_q8 && apply;
                hipGraph_t graph{};
                hipGraphExec_t exec{};
                if (capture) ck(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                const bool wrote = fused_gr_read_multi(a, rows, scratch.ptr, stream);
                if ((paired_down || paired_up) && pair_dispatches(rows) - before !=
                    (variant && rows <= (paired_up ? 3 : 1) ? 1u : 0u)) {
                    std::fprintf(stderr, "HC: incorrect paired dispatch T=%d variant=%d\n", rows, variant);
                    return 1;
                }
                if (capture) {
                    ck(hipStreamEndCapture(stream, &graph));
                    ck(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    ck(hipGraphLaunch(exec, stream));
                }
                if (paired_up && use_q8) {
                    ck(hipMemsetAsync(native.ptr, 0xa5, native.n, stream));
                    for (int t = 0; t < rows; ++t)
                        native_quantize_q8_1(mixed + t * N, native.ptr + slot(t) * QB, N, 1, stream);
                }
                ck(hipStreamSynchronize(stream));
                if (capture) { ck(hipGraphExecDestroy(exec)); ck(hipGraphDestroy(graph)); }
                if (wrote != use_q8) std::abort();
                std::vector<unsigned char> have;
                R.append(have); lo.append(have); rs.append(have); io.append(have); mix.append(have); quant.append(have);
                if (paired_up && use_q8) {
                    std::vector<unsigned char> reference, counters;
                    native.append(reference);
                    qcnt.append(counters);
                    if (std::memcmp(have.data() + have.size() - quant.n, reference.data(), quant.n) ||
                        counters != std::vector<unsigned char>(counters.size(), 0)) {
                        std::fprintf(stderr, "HC Up Q8 mismatch T=%d mode=%d variant=%d\n", rows, mode, variant);
                        return 1;
                    }
                }
                if (paired_down) scratch.append(have);
                if (!variant) oracle.swap(have);
                else if (oracle != have) {
                    std::fprintf(stderr, "HC %s mismatch T=%d apply=%d inject=%d q8=%d\n",
                                 paired_up ? "Up pair" : paired_down ? "Down pair" : "Up FP16", rows, apply, use_inject, use_q8);
                    return 1;
                }
            }
        }
    ck(hipStreamDestroy(stream));
    std::puts(paired_up ? "HC Up pair: BF16/FP16, no-counter, unaligned, graph and native Q8_1 bytes PASS" :
              paired_down ? "HC Down pair: raw partials, state, graph and Q8_1 bytes PASS"
                          : "HC Up FP16: canonical BF16 prefill, state, graph and Q8_1 bytes PASS");
}
