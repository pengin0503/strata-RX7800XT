// GDN prompt stage bench (production-linked): one layer's gates + conv + recurrence/out through the public entry points,
// timed per piece, at the prompt lengths of the 4K / 16K / 32K tables.  Unlike gdn_chunked --bench it sets NO environment:
// the STRATA_GDN_* knobs (and the arch defaults a real run would apply, passed by the caller) are read as they are, so one
// process measures one knob set.  It prints a hash of the output rows and the final state, so an "exact" knob can be
// checked bit for bit against the default run, and a split-call hash (the prompt cut at an unaligned token, state carried)
// for the continuation gate.
//
//   gdn_stage_bench [T ...]        default T = 4096 16384 32768
//   env GDN_BENCH_REPS=N           timed repeats (median), default 7
//   env GDN_BENCH_SPLIT=0          skip the split-call hash
#include "strata/prefill/kernels.hpp"
#include "gdn_test_geometry.hpp"
#include <cstring>
#include "strata/kernels/gfx_arch.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
using namespace strata::prefill::test_gdn;
void ck(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(e)); std::exit(2); }
}
template<class X> X* up(const std::vector<X>& v) {
    X* p = nullptr;
    ck(cudaMalloc(&p, v.size() * sizeof(X)), "malloc");
    ck(cudaMemcpy(p, v.data(), v.size() * sizeof(X), cudaMemcpyHostToDevice), "upload");
    return p;
}
template<class X> std::vector<X> down(const X* p, size_t n) {
    std::vector<X> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(X), cudaMemcpyDeviceToHost), "download");
    return v;
}
uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const unsigned char* b = static_cast<const unsigned char*>(p);
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}
struct Rng {
    std::mt19937 g{7};
    std::normal_distribution<float> n{0, 1};
    std::uniform_real_distribution<float> u{0, 1};
};
}

int main(int argc, char** argv) {
    std::vector<int64_t> lens;
    for (int i = 1; i < argc; ++i) lens.push_back(std::atoll(argv[i]));
    if (lens.empty()) lens = {4096, 16384, 32768};
    if (*std::min_element(lens.begin(), lens.end()) <= 0) return 2;
    const char* rp = std::getenv("GDN_BENCH_REPS");
    const int reps = rp ? std::max(1, std::atoi(rp)) : 7;
    const bool do_split = !(std::getenv("GDN_BENCH_SPLIT") && std::atoi(std::getenv("GDN_BENCH_SPLIT")) == 0);
    int dev = 0, count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == cudaSuccess && count == 0)) return 77;
    ck(status, "device count");
    cudaDeviceProp props{};
    ck(cudaGetDevice(&dev), "device"); ck(cudaGetDeviceProperties(&props, dev), "props");
#if defined(__linux__)
    const bool check_fp32_bundle = std::getenv("GDN_BENCH_FP32_BUNDLE_CHECK") != nullptr;
    if (check_fp32_bundle && (HK != 16 || HV != 32 || C != 8192)) return 77;
    const char* bundle_gate = std::getenv("GDN_BENCH_BUNDLE_GATE_CHECK");
    const bool check_bundle_gate = bundle_gate != nullptr;
    const bool check_gram_gate = check_bundle_gate || std::getenv("GDN_BENCH_GRAM_GATE_CHECK") != nullptr;
    const bool check_compact = std::getenv("GDN_BENCH_COMPACT_SCAN_CHECK") != nullptr;
    const bool check_factors = check_compact || check_gram_gate || std::getenv("GDN_BENCH_FACTORS_CHECK") != nullptr;
    const bool check_bundle_norm = (bundle_gate && std::strcmp(bundle_gate, "1") == 0) ||
                                   std::getenv("GDN_BENCH_CONV_BUNDLE_NORM_CHECK") != nullptr;
    const bool check_bundle = check_bundle_gate || check_bundle_norm || std::getenv("GDN_BENCH_CONV_BUNDLE_CHECK") != nullptr;
    const bool check_causal_p = std::getenv("GDN_BENCH_CAUSAL_P_CHECK") != nullptr;
    const bool check_direct_out = std::getenv("GDN_BENCH_DIRECT_OUT_CHECK") != nullptr;
    const bool check_vhalf = std::getenv("GDN_BENCH_V_HALF_CHECK") != nullptr;
    const bool check_conv = std::getenv("GDN_BENCH_CONV_NORM_CHECK") != nullptr;
    const bool check_rms = std::getenv("GDN_BENCH_RMS_CHECK") != nullptr;
    const bool check_decay = std::getenv("GDN_BENCH_DECAY_CHECK") != nullptr;
    if ((check_bundle || check_fp32_bundle) && *std::min_element(lens.begin(), lens.end()) < 2048) return 2;
    if ((check_fp32_bundle || std::getenv("GDN_BENCH_REG_CHECK") || std::getenv("GDN_BENCH_GRAM_CHECK") || check_decay || check_rms || check_conv || check_vhalf || check_direct_out || check_causal_p || check_bundle || check_factors) &&
        (!strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101") || props.warpSize != 32)) return 77;
#endif
    std::printf("device=%s CUs=%d\n", props.gcnArchName, props.multiProcessorCount);
    for (const char* k : {"STRATA_GDN_CHUNKED", "STRATA_GDN_HEAD", "STRATA_GDN_PP", "STRATA_GDN_CONVL2", "STRATA_GDN_NOY",
                          "STRATA_GDN_CONV_SERIAL", "STRATA_GDN_REC_HEADS", "STRATA_PF_GDN_REG_L2"})
        std::printf("env %s=%s\n", k, std::getenv(k) ? std::getenv(k) : "(unset)");
    const int64_t Tmax = *std::max_element(lens.begin(), lens.end());
    Rng r;
    std::vector<float> qkv(Tmax * C), ab(Tmax * 2 * HV), dt(HV), ssm_a(HV), cw(C * 4), hist0(C * 3), z(Tmax * ROW), gamma(S),
        state0(S * ROW);
    for (auto& x : qkv) x = r.n(r.g);
    for (int64_t t = 0; t < Tmax; ++t)
        for (int j = 0; j < HV; ++j) { ab[t * 2 * HV + j] = r.n(r.g) - 1; ab[t * 2 * HV + HV + j] = r.n(r.g); }
    for (auto& x : dt) x = r.n(r.g);
    for (auto& x : ssm_a) x = -(0.5f + r.u(r.g));
    for (auto& x : cw) x = 0.4f * r.n(r.g);
    for (auto& x : hist0) x = r.n(r.g);
    for (auto& x : z) x = r.n(r.g);
    for (auto& x : gamma) x = 0.5f + r.u(r.g);
    for (auto& x : state0) x = 0.05f * r.n(r.g);
#if defined(__linux__)
    if (check_gram_gate || check_fp32_bundle) {
        for (int j = 0; j < 3; ++j) {
            dt[j] = 0.0f;
            const float z = j == 0 ? std::nextafter(20.0f, 0.0f) :
                            j == 1 ? 20.0f : std::nextafter(20.0f, 21.0f);
            for (int64_t t = 0; t < Tmax; ++t) ab[t * 2 * HV + j] = z;
        }
    }
    if (check_bundle || check_fp32_bundle) {
        // Opposite contraction orders give 0 versus -2^-12 before
        // SiLU. Check both the last and penultimate cell of the strip.
        for (int j : {14, 15}) {
            const int c = 2 * HK * S + j;
            qkv[(j - 3) * C + c] = 16386.f;
            qkv[(j - 2) * C + c] = -16384.f;
            cw[c*4] = 1.f - 0x1p-13f;
            cw[c*4 + 1] = 1.f;
            cw[c*4 + 2] = cw[c*4 + 3] = 0.f;
        }
    }
#endif
    auto dqkv = up(qkv), dab = up(ab), ddt = up(dt), dssm = up(ssm_a), dcw = up(cw), dz = up(z), dgamma = up(gamma);
    std::vector<float>().swap(qkv); std::vector<float>().swap(z);
    float *dgate = nullptr, *dbeta = nullptr, *dh = nullptr, *dhist = nullptr, *dstate = nullptr, *dy = nullptr;
    uint16_t* dy16 = nullptr;
    const int64_t ld = ROW + 8;
    ck(cudaMalloc(&dgate, (Tmax+64) * HV * 4), "m"); ck(cudaMalloc(&dbeta, (Tmax+64) * HV * 4), "m");
    size_t extra_h = 0;
#if defined(__linux__)
    if (check_fp32_bundle) extra_h = 64 * C;
#endif
    ck(cudaMalloc(&dh, (Tmax * C + extra_h) * 4), "m"); ck(cudaMalloc(&dhist, C * 3 * 4), "m");
    ck(cudaMalloc(&dstate, S * ROW * 4), "m"); ck(cudaMalloc(&dy, Tmax * ROW * 4), "m");
    ck(cudaMalloc(&dy16, (Tmax * ld + 8) * 2), "m");
    cudaEvent_t e0, e1, e2;
    ck(cudaEventCreate(&e0), "ev"); ck(cudaEventCreate(&e1), "ev"); ck(cudaEventCreate(&e2), "ev");
    auto reset = [&] {
        ck(cudaMemcpy(dhist, hist0.data(), hist0.size() * 4, cudaMemcpyHostToDevice), "reset");
        ck(cudaMemcpy(dstate, state0.data(), state0.size() * 4, cudaMemcpyHostToDevice), "reset");
    };
#if defined(__linux__)
    if (check_fp32_bundle) {
        using namespace strata::prefill;
        if (unsetenv("STRATA_GDN_CONV_SERIAL") || setenv("STRATA_GDN_CONVL2", "0", 1)) return 2;
        const GdnGateWork job{dab, ddt, dssm, dgate, dbeta};
        for (int64_t T : lens) {
            const size_t cells = size_t(T) * C, gw = size_t(T + 64) * HV;
            const auto run = [&](const char* mode) {
                reset();
                ck(cudaMemset(dh, *mode == '0' ? 0x55 : 0xaa, cells*4), "poison H");
                ck(cudaMemset(dh + cells, 0x5a, extra_h*4), "H guard");
                ck(cudaMemset(dgate, 0x5a, gw*4), "gate guard");
                ck(cudaMemset(dbeta, 0x5a, gw*4), "beta guard");
                const auto path = gdn_conv_fp32_bundle(mode, dhist, dqkv, dcw, dh, T, 1e-6f, job, nullptr);
                if (path == GdnOnceRoute::control) {
                    gdn_gates(dab, ddt, dssm, dgate, dbeta, T, nullptr);
                    gdn_conv(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr);
                }
                return path;
            };
            if (run("0") != GdnOnceRoute::control) return 2;
            const auto ref = down(dh, cells + extra_h), history = down(dhist, C*3);
            const auto gate = down(dgate, gw), beta = down(dbeta, gw);
            if (run("1") != GdnOnceRoute::once) return 2;
            const auto same = [](const auto& a, const auto& b) {
                return !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
            };
            if (!same(ref, down(dh, cells + extra_h)) || !same(history, down(dhist, C*3)) ||
                !same(gate, down(dgate, gw)) || !same(beta, down(dbeta, gw))) {
                std::fprintf(stderr, "FP32 bundle mismatch T=%lld\n", (long long)T);
                return 1;
            }
            std::printf("PASS GDN FP32 bundle T=%lld C=%d HV=%d\n", (long long)T, C, HV);
        }
        return 0;
    }
    if (std::getenv("GDN_BENCH_GRAM_CHECK") || check_decay || check_rms || check_conv || check_vhalf || check_direct_out || check_causal_p || check_bundle || check_factors) {
        const char* trial = check_compact ? "compact scan" : check_bundle_gate ? "conv bundle+Gram gate" : check_gram_gate ? "Gram gate" : check_factors ? "factors" : check_bundle_norm ? "conv bundle+norm" : check_bundle ? "conv bundle" : check_causal_p ? "causal P" : check_direct_out ? "direct out" : check_vhalf ? "V half" : check_conv ? "conv norm" : check_rms ? "RMS" : check_decay ? "decay" : "Gram";
        using namespace strata::prefill;
        if (setenv("STRATA_GDN_CHUNKED", "1", 1) || setenv("STRATA_GDN_FUSE_GFX11", "1", 1) ||
            setenv("STRATA_GDN_FUSE", "1", 1) || setenv("STRATA_GDN_CHUNKED_MIN", "2048", 1) ||
            setenv("STRATA_GDN_MMA", "0", 1) || setenv("STRATA_GDN_CHUNKED_SPLIT", "0", 1) ||
            setenv("STRATA_RDNA3_WMMA_SWIZZLE", "0", 1)) return 2;
        for (int64_t T : lens) {
            // T/P live at the start of dy, before the scan; compare
            // the padded last chunk as well as every output, state and history.
            const size_t tp_bytes = size_t((T + 15) / 16) * HV * 512 * sizeof(uint16_t);
            const size_t cells = size_t(T) * ld + 8;
            const GdnGateWork job{dab, ddt, dssm, dgate, dbeta};
            if (!check_bundle && !check_gram_gate) gdn_gates(dab, ddt, dssm, dgate, dbeta, T, nullptr);
            auto run = [&](bool once) {
                const bool use_gram = check_factors || check_causal_p || (!check_bundle && !check_direct_out && !check_vhalf && !check_conv && !check_rms && !check_decay && once);
                const bool use_decay = check_factors || check_rms || (check_decay && once);
                const bool use_norm = check_bundle_norm || (check_conv && once);
                if (check_bundle) {
                    ck(cudaMemset(dgate + T * HV, 0x59, 64 * HV * 4), "guard gates");
                    ck(cudaMemset(dbeta + T * HV, 0x59, 64 * HV * 4), "guard beta");
                    ck(cudaMemset(reinterpret_cast<uint16_t*>(dh) + T * C, 0x59, 64 * C * 2), "guard H16");
                    if (setenv("STRATA_PF_GDN_CONV_BUNDLE", check_bundle_gate || once ? "1" : "0", 1)) return false;
                    ck(cudaMemset(dgate, once ? 0xaa : 0x55, size_t(T) * HV * 4), "poison gates");
                    ck(cudaMemset(dbeta, once ? 0xaa : 0x55, size_t(T) * HV * 4), "poison beta");
                }
                if (check_gram_gate) {
                    ck(cudaMemset(dgate, 0x37, size_t(T) * HV * sizeof(float)), "poison gate");
                    ck(cudaMemset(dbeta, 0x37, size_t(T) * HV * sizeof(float)), "poison beta");
                    if (!check_bundle_gate && setenv("STRATA_PF_GDN_CONV_BUNDLE", "", 1)) return false;
                }
                if (setenv("STRATA_PF_GDN_GRAM_GATE", check_gram_gate ? (once ? "1" : "0") : "", 1) ||
                    setenv("STRATA_PF_GDN_FACTORS_ONCE", check_factors ? (check_compact || check_gram_gate || once ? "1" : "0") : "", 1) ||
                    setenv("STRATA_PF_GDN_GRAM_ONCE", use_gram ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_DECAY_ONCE", use_decay ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_RMS_SHARE", check_compact || (check_rms && once) ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_CONV_NORM_ONCE", use_norm ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_COMPACT_SCAN", check_compact ? (once ? "1" : "0") : "", 1) ||
                    setenv("STRATA_PF_GDN_V_HALF", check_vhalf && once ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_DIRECT_OUT", check_direct_out && once ? "1" : "0", 1) ||
                    setenv("STRATA_PF_GDN_CAUSAL_P", check_causal_p && once ? "1" : "0", 1)) return false;
                reset();
                ck(cudaMemset(dy, once ? 0xaa : 0x55, tp_bytes), "poison TP");
                ck(cudaMemset(dy16, 0x5a, cells * 2), "protect padding");
                ck(cudaMemset(dh, once ? 0xaa : 0x55, size_t(T) * C * 2), "poison H16");
                GdnOnceRoute gram{}, decay{}, rms{}, norm{}, vhalf{};
                GdnScanRoute scan{};
                return gdn_conv_recurrence_fused(dhist, dqkv, dcw, dh, dstate, dgate, dbeta, dz, dgamma,
                                                1e-6f, 1e-6f, dy, dy16, T, nullptr, ld, &gram, &decay, &rms, &norm, &vhalf, &scan,
                                                check_bundle || check_gram_gate ? &job : nullptr) &&
                       scan.compact == (!check_compact ? GdnOnceRoute::other :
                                        once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       scan.gram_gate == (!check_gram_gate ? GdnOnceRoute::other :
                                          once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       scan.factors == (!check_factors ? GdnOnceRoute::other :
                                        check_compact || check_gram_gate || once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       scan.bundle == (!check_bundle ? GdnOnceRoute::other :
                                       once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       gram == (use_gram ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       decay == (use_decay ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       rms == (!use_decay ? GdnOnceRoute::other : check_compact || (check_rms && once) ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       norm == (use_norm ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       vhalf == (use_decay ? GdnOnceRoute::other : check_vhalf && once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       scan.direct_out == (use_decay || (check_vhalf && once) ? GdnOnceRoute::other :
                                          check_direct_out && once ? GdnOnceRoute::once : GdnOnceRoute::control) &&
                       scan.causal_p == (!use_gram || use_decay || ((check_direct_out || check_vhalf) && once) ? GdnOnceRoute::other :
                                         check_causal_p && once ? GdnOnceRoute::once : GdnOnceRoute::control);
            };
            if (!run(false)) return 2;
            auto tp = down(reinterpret_cast<const uint8_t*>(dy), tp_bytes);
            const auto out = down(dy16, cells);
            const auto gates = check_bundle ? down(dgate, size_t(T) * HV) : std::vector<float>{};
            const auto beta = check_bundle ? down(dbeta, size_t(T) * HV) : std::vector<float>{};
            if (check_bundle_gate &&
                (!std::all_of(gates.begin(), gates.end(), [](float g) { return std::isfinite(g) && g < 0; }) ||
                 !std::all_of(beta.begin(), beta.end(), [](float b) { return b > 0 && b < 1; }))) return 1;
            const auto h16 = (check_bundle || check_conv) ? down(reinterpret_cast<const uint16_t*>(dh), size_t(T) * C) : std::vector<uint16_t>{};
            const auto state = down(dstate, S * ROW), hist = down(dhist, C * 3);
            if (!run(true)) return 2;
            if (check_gram_gate) {
                for (auto* p : {dgate, dbeta})
                    for (auto b : down(reinterpret_cast<const uint8_t*>(p), size_t(T) * HV * sizeof(float)))
                        if (b != 0x37) return 1;
            }
            if (check_bundle) {
                for (auto* ptr : {dgate, dbeta})
                    for (auto b : down(reinterpret_cast<const uint8_t*>(ptr + T * HV), 64 * HV * 4))
                        if (b != 0x59) return 1;
                for (auto b : down(reinterpret_cast<const uint8_t*>(dh) + T * C * 2, 64 * C * 2))
                    if (b != 0x59) return 1;
            }
            const auto got = down(dy16, cells);
            auto got_tp = down(reinterpret_cast<const uint8_t*>(dy), tp_bytes);
            if (check_causal_p || check_factors) {
                bool factors[256]{};
                if (check_factors)
                    for (int plane = 0; plane < 3; ++plane)
                        for (int lane = 0; lane < 16; ++lane)
                            factors[gdn_factor_slot(plane, lane)] = true;
                for (size_t tile = 0; tile < tp_bytes; tile += 1024) for (int row = 0; row < 16; ++row) {
                    for (int c = row + 1; c < 16; ++c) {
                        // The new writer must leave only the implicit +0
                        // cells untouched, and the scan must ignore poison.
                        const size_t off = tile + (256 + row * 16 + c) * 2;
                        const size_t word = (off - tile) / 4;
                        if (!factors[word] && (got_tp[off] != 0xaa || got_tp[off + 1] != 0xaa)) return 1;
                        if (check_gram_gate || check_compact) {
                            // Both sides already use the packed factors.
                            // Verify them directly before normalizing P;
                            // remaining padded cells keep distinct poison.
                            if (factors[word] && (tp[off] != got_tp[off] || tp[off + 1] != got_tp[off + 1])) return 1;
                            if (!factors[word] && (tp[off] != 0x55 || tp[off + 1] != 0x55)) return 1;
                            tp[off] = tp[off + 1] = 0;
                        }
                        got_tp[off] = got_tp[off + 1] = 0;
                    }
                }
            }
            if (tp != got_tp || out != got ||
                (check_bundle && !check_bundle_gate && (std::memcmp(gates.data(), down(dgate, gates.size()).data(), gates.size() * sizeof(float)) ||
                                  std::memcmp(beta.data(), down(dbeta, beta.size()).data(), beta.size() * sizeof(float)))) ||
                ((check_bundle || check_conv) && h16 != down(reinterpret_cast<const uint16_t*>(dh), size_t(T) * C)) ||
                std::memcmp(state.data(), down(dstate, S * ROW).data(), state.size() * sizeof(float)) ||
                std::memcmp(hist.data(), down(dhist, C * 3).data(), hist.size() * sizeof(float))) {
                std::fprintf(stderr, "GDN %s mismatch T=%lld\n", trial, (long long) T);
                return 1;
            }
            for (size_t i = 0; i < cells; ++i)
                if ((i % ld >= ROW || i >= size_t(T) * ld) && got[i] != 0x5a5a) return 1;
            std::printf("PASS GDN %s once T=%lld TP=%zu bytes\n", trial, (long long) T, tp_bytes);
        }
        return 0;
    }
    if (std::getenv("GDN_BENCH_REG_CHECK")) {
        // Compare every live convolution and history byte. Force the original
        // CONVL2=1, then demand a real candidate launch, never a fallback.
        if (unsetenv("STRATA_GDN_CONV_SERIAL") || setenv("STRATA_GDN_CONVL2", "1", 1) ||
            setenv("STRATA_PF_GDN_REG_L2", "0", 1)) return 2;
        for (int64_t T : lens) {
            const size_t cells = (size_t) T * C;
            reset();
            ck(cudaMemset(dh, 0x55, cells * 4), "poison A");
            strata::prefill::gdn_conv(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr);
            const auto ref = down(dh, cells + extra_h), history = down(dhist, C * 3);
            reset();
            ck(cudaMemset(dh, 0xaa, cells * 4), "poison B");
            if (!strata::prefill::gdn_conv_reg_l2(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr)) {
                std::fprintf(stderr, "register L2 not dispatched T=%lld\n", (long long) T);
                return 2;
            }
            const auto got = down(dh, cells), end = down(dhist, C * 3);
            if (std::memcmp(ref.data(), got.data(), cells * 4) ||
                std::memcmp(history.data(), end.data(), C * 3 * 4)) {
                std::fprintf(stderr, "register L2 mismatch T=%lld\n", (long long) T);
                return 1;
            }
            std::printf("PASS GDN register L2 T=%lld C=%d HV=%d\n", (long long) T, C, HV);
        }
        return 0;
    }
#endif
    auto layer = [&](int64_t t0, int64_t n) {   // the prompt-path order: gates, conv, recurrence (+ norm)
        strata::prefill::gdn_gates(dab + t0 * 2 * HV, ddt, dssm, dgate + t0 * HV, dbeta + t0 * HV, n, nullptr);
        if (strata::prefill::gdn_conv_recurrence_fused(dhist, dqkv + t0 * C, dcw, dh, dstate, dgate + t0 * HV, dbeta + t0 * HV,
                                                       dz + t0 * ROW, dgamma, 1e-6f, 1e-6f, dy, dy16 + t0 * ld, n, nullptr, ld))
            return;
        strata::prefill::gdn_conv(dhist, dqkv + t0 * C, dcw, dh + t0 * C, n, 1e-6f, nullptr);
        strata::prefill::gdn_recurrence(dstate, dh + t0 * C, dgate + t0 * HV, dbeta + t0 * HV, dz + t0 * ROW, dgamma, 1e-6f,
                                        dy, dy16 + t0 * ld, n, nullptr, ld);
    };
    if (std::getenv("GDN_BENCH_CHECK")) {   // fused / unfused chunked path against the FP32 sequential kernels, and a split-call check
        for (int64_t T : lens) {
            auto half = [](uint16_t b) { __half_raw x; x.x = b; return __half2float(__half(x)); };
            struct R { std::vector<uint16_t> y; std::vector<float> st, hist; };
            auto grab = [&] { return R{down(dy16, T * ld), down(dstate, S * ROW), down(dhist, C * 3)}; };
            auto prep = [&] { reset(); strata::prefill::gdn_gates(dab, ddt, dssm, dgate, dbeta, T, nullptr); };
            prep();
            strata::prefill::gdn_conv(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr);
            strata::prefill::gdn_recurrence_variant(5, dstate, dh, dgate, dbeta, dz, dgamma, 1e-6f, dy, dy16, T, nullptr, ld);
            ck(cudaDeviceSynchronize(), "sync");
            const R ref = grab();
            prep();
            strata::prefill::gdn_conv(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr);
            strata::prefill::gdn_recurrence(dstate, dh, dgate, dbeta, dz, dgamma, 1e-6f, dy, dy16, T, nullptr, ld);
            ck(cudaDeviceSynchronize(), "sync");
            const R unf = grab();
            prep();
            const bool f = strata::prefill::gdn_conv_recurrence_fused(dhist, dqkv, dcw, dh, dstate, dgate, dbeta, dz, dgamma, 1e-6f,
                                                                      1e-6f, dy, dy16, T, nullptr, ld);
            ck(cudaDeviceSynchronize(), "sync");
            const R fus = grab();
            auto err = [&](const R& a, const R& b, const char* what) {
                double sq = 0, rf = 0, mx = 0, mr = 0, ssq = 0, srf = 0;
                for (int64_t t = 0; t < T; ++t)
                    for (int d = 0; d < ROW; ++d) {
                        const double x = half(a.y[t * ld + d]), y = half(b.y[t * ld + d]);
                        sq += (x - y) * (x - y); rf += x * x; mx = std::max(mx, std::fabs(x - y)); mr = std::max(mr, std::fabs(x));
                    }
                for (size_t i = 0; i < a.st.size(); ++i) { const double x = a.st[i], y = b.st[i]; ssq += (x - y) * (x - y); srf += x * x; }
                double hm = 0;
                for (size_t i = 0; i < a.hist.size(); ++i) hm = std::max(hm, (double) std::fabs(a.hist[i] - b.hist[i]));
                std::printf("CHECK T=%lld %s: y_rms=%.3e y_max=%.3e (ref max %.3e) state_rms=%.3e hist_maxdiff=%.1e\n", (long long) T, what,
                            std::sqrt(sq / std::max(rf, 1e-30)), mx, mr, std::sqrt(ssq / std::max(srf, 1e-30)), hm);
            };
            err(ref, unf, "unfused-vs-fp32");
            if (f) err(ref, fus, "fused-vs-fp32"); else std::printf("CHECK T=%lld fused path not taken\n", (long long) T);
            if (f) err(unf, fus, "fused-vs-unfused");
            if (f) {   // continuation: the fused path in two calls (odd cut) against one call
                reset();
                const int64_t cut = (T / 2) | 1;
                auto call = [&](int64_t t0, int64_t n) {
                    strata::prefill::gdn_gates(dab + t0 * 2 * HV, ddt, dssm, dgate + t0 * HV, dbeta + t0 * HV, n, nullptr);
                    strata::prefill::gdn_conv_recurrence_fused(dhist, dqkv + t0 * C, dcw, dh, dstate, dgate + t0 * HV, dbeta + t0 * HV,
                                                               dz + t0 * ROW, dgamma, 1e-6f, 1e-6f, dy, dy16 + t0 * ld, n, nullptr, ld);
                };
                call(0, cut); call(cut, T - cut);
                ck(cudaDeviceSynchronize(), "sync");
                err(fus, grab(), "fused split-vs-whole");
            }
        }
        return 0;
    }
    for (int64_t T : lens) {
        std::vector<float> conv_ms, rec_ms;
        for (int round = -2; round < reps; ++round) {
            reset();
            ck(cudaEventRecord(e0), "ev");
            strata::prefill::gdn_gates(dab, ddt, dssm, dgate, dbeta, T, nullptr);
            const bool fused = strata::prefill::gdn_conv_recurrence_fused(dhist, dqkv, dcw, dh, dstate, dgate, dbeta, dz, dgamma,
                                                                          1e-6f, 1e-6f, dy, dy16, T, nullptr, ld);
            if (!fused) strata::prefill::gdn_conv(dhist, dqkv, dcw, dh, T, 1e-6f, nullptr);
            ck(cudaEventRecord(e1), "ev");   // fused: conv and recurrence are both inside the FIRST piece
            if (!fused) strata::prefill::gdn_recurrence(dstate, dh, dgate, dbeta, dz, dgamma, 1e-6f, dy, dy16, T, nullptr, ld);
            ck(cudaEventRecord(e2), "ev");
            ck(cudaEventSynchronize(e2), "sync");
            float a = 0, b = 0;
            ck(cudaEventElapsedTime(&a, e0, e1), "t"); ck(cudaEventElapsedTime(&b, e1, e2), "t");
            if (round >= 0) { conv_ms.push_back(a); rec_ms.push_back(b); }
        }
        std::sort(conv_ms.begin(), conv_ms.end()); std::sort(rec_ms.begin(), rec_ms.end());
        const double cm = conv_ms[conv_ms.size() / 2], rm = rec_ms[rec_ms.size() / 2];
        // hashes of one clean whole-prompt run (the state is the one-call result)
        reset(); layer(0, T); ck(cudaDeviceSynchronize(), "sync");
        const auto y16 = down(dy16, T * ld); const auto st = down(dstate, S * ROW);
        uint64_t hy = 1469598103934665603ull;
        for (int64_t t = 0; t < T; ++t) hy = fnv(y16.data() + t * ld, ROW * 2, hy);   // padding columns excluded
        const uint64_t hs = fnv(st.data(), st.size() * 4);
        bool same = true;
        if (do_split) {
            const int64_t cut = (T / 2) | 1;   // unaligned (odd) split point
            reset(); layer(0, cut); layer(cut, T - cut); ck(cudaDeviceSynchronize(), "sync");
            const auto y2 = down(dy16, T * ld); const auto s2 = down(dstate, S * ROW);
            uint64_t hy2 = 1469598103934665603ull;
            for (int64_t t = 0; t < T; ++t) hy2 = fnv(y2.data() + t * ld, ROW * 2, hy2);
            same = hy == hy2 && hs == fnv(s2.data(), s2.size() * 4);
        }
        std::printf("STAGE T=%lld gates_conv_ms=%.4f rec_out_ms=%.4f sum_ms=%.4f y_hash=%016llx state_hash=%016llx split_same=%d\n",
                    (long long) T, cm, rm, cm + rm, (unsigned long long) hy, (unsigned long long) hs, same);
    }
    return 0;
}
