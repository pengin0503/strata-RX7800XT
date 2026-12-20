// src/prefill/gr_upmix_parity.cu - the hyper-connection read's fused up projection + mix (gr_upmix, STRATA_HC_UPMIX=1)
// against the default pair (Gemm::bf16 - cuBLAS - writing `gated`, then gr_mix_r), on synthetic inputs of the compiled
// geometry.  Where cuBLAS's kernel sums K in the fused kernel's order the outputs are the
// same bits (CUDA 13.3 on an RTX 5090 from 33 tokens - the prompt path's default there); elsewhere FP32 rounding: the
// check bounds max |diff| / max |value| of `mixed`, counts the BF16 / FP16 images that differ, and measures both
// against an FP64 reference on sampled tokens (the fused one must be as close to it as cuBLAS).
//   gr_upmix_parity            the checks (T = 1 .. 32768)
//   gr_upmix_parity --bench    and the timings of the pair and the fused kernel at T = 2048 / 8192 / 32768
//   hip_gr_upmix_parity --exact-q8    bitwise S23 vs compact, both activation modes (Linux gfx1101 / q4_lite)
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr auto geom = strata::core::kCompiledGeometry;
constexpr int N = geom.n_embd, HC = geom.hc, D = N * HC, LR = geom.hc_lr;

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
float from_bf16(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// FP16 (IEEE binary16) from a float, round to nearest even; values beyond 65504 saturate (the engine's hf_sat)
uint16_t to_f16(float f) {
    f = std::fmin(std::fmax(f, -65504.0f), 65504.0f);
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xffu) - 127;
    uint32_t m = u & 0x7fffffu;
    if (e < -25) return (uint16_t) sign;
    if (e < -14) {   // subnormal
        m |= 0x800000u;
        const int sh = -e - 1;   // 14 .. 24
        uint32_t r = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u), half = 1u << (sh - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return (uint16_t) (sign | r);
    }
    uint32_t r = ((uint32_t) (e + 15) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return (uint16_t) (sign | r);
}
float from_f16(uint16_t h) {
    const uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    float f = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 0x400u), (int) e - 25);
    return (h & 0x8000u) ? -f : f;
}
bool ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
    return e == cudaSuccess;
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    if (!ck(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc")) std::exit(2);
    return p;
}

struct Inputs {
    int64_t T;
    bool f16;   // lo16 holds FP16 bits (the HIP FP16 prompt path); w_up stays BF16
    std::vector<uint16_t> lo16, wu;
    std::vector<float> R, rs, w;
    uint16_t *d_lo16, *d_wu;
    float *d_R, *d_rs, *d_w;
    Inputs(int64_t t, uint32_t seed, bool as_f16 = false) : T(t), f16(as_f16) {
        std::mt19937 g(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        lo16.resize((size_t) T * LR);
        for (auto& x : lo16) x = f16 ? to_f16(nd(g) * 0.5f) : to_bf16(nd(g) * 0.5f);   // silu outputs: O(1) and below
        wu.resize((size_t) D * LR);
        for (auto& x : wu) x = to_bf16(nd(g) * 0.12f);              // gated ~ N(0, ~1): sigmoid in its live range
        R.resize((size_t) T * D);
        for (auto& x : R) x = nd(g) * 3.0f;
        rs.resize((size_t) T * HC);
        for (auto& x : rs) x = 0.2f + 0.3f * std::fabs(nd(g));
        w.resize(D);
        for (auto& x : w) x = 1.0f + 0.1f * nd(g);
        d_lo16 = dalloc<uint16_t>(lo16.size());
        d_wu = dalloc<uint16_t>(wu.size());
        d_R = dalloc<float>(R.size());
        d_rs = dalloc<float>(rs.size());
        d_w = dalloc<float>(w.size());
        if (!ck(cudaMemcpy(d_lo16, lo16.data(), lo16.size() * 2, cudaMemcpyHostToDevice), "lo16")) std::exit(2);
        if (!ck(cudaMemcpy(d_wu, wu.data(), wu.size() * 2, cudaMemcpyHostToDevice), "wu")) std::exit(2);
        if (!ck(cudaMemcpy(d_R, R.data(), R.size() * 4, cudaMemcpyHostToDevice), "R")) std::exit(2);
        if (!ck(cudaMemcpy(d_rs, rs.data(), rs.size() * 4, cudaMemcpyHostToDevice), "rs")) std::exit(2);
        if (!ck(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "w")) std::exit(2);
    }
    ~Inputs() { cudaFree(d_lo16); cudaFree(d_wu); cudaFree(d_R); cudaFree(d_rs); cudaFree(d_w); }
};

struct Outputs {
    float* mixed;
    uint16_t *bf, *h;
    explicit Outputs(int64_t T) {
        mixed = dalloc<float>((size_t) T * N);
        bf = dalloc<uint16_t>((size_t) T * N);
        h = dalloc<uint16_t>((size_t) T * N);
    }
    ~Outputs() { cudaFree(mixed); cudaFree(bf); cudaFree(h); }
};

#if defined(STRATA_USE_HIP) && defined(__linux__)
// Different poison on each side catches even a common missing output. One
// extra row catches an overstore at the ragged end. The candidate's FP32
// image may be disabled, but the actual control still writes all live rows.
template<class U>
bool same_images(U* a, U* b, size_t n, bool compare, const char* name) {
    const size_t bytes = (n + N) * sizeof(U);
    std::vector<uint8_t> x(bytes), y(bytes);
    if (!ck(cudaMemcpy(x.data(), a, bytes, cudaMemcpyDeviceToHost), name) ||
        !ck(cudaMemcpy(y.data(), b, bytes, cudaMemcpyDeviceToHost), name)) return false;
    const size_t live = n * sizeof(U);
    if (compare && std::memcmp(x.data(), y.data(), live) != 0) return false;
    for (size_t i = live; i < bytes; ++i)
        if (x[i] != 0xff || y[i] != 0xa5) return false;
    if (!compare && !std::all_of(y.begin(), y.begin() + live, [](uint8_t v) { return v == 0xa5; }))
        return false;
    return true;
}

// Compare *the same* opted-in S23 WMMA and mix, not S23 against hipBLASLt.
// Include BF16 halfway cases, signed zero and subnormal half scales.
int check_compact(cudaStream_t st, int64_t limit, bool f16) {
    constexpr size_t elems = size_t(D) * LR;
    Inputs in(limit, 867, f16);
    Outputs ref(limit + 1), got(limit + 1);
    std::mt19937 rng(518);
    std::vector<uint8_t> image(elems + elems / 16);
    for (size_t j = 0; j < elems / 32; ++j) {
        const uint16_t scale = uint16_t((j & 1 ? 0x8000 : 0) |
            (j % 53 == 0 ? j % 3 : 0x1400 + (rng() & 1023)));
        std::memcpy(image.data() + elems + j * 2, &scale, 2);
        for (size_t k = 32 * j; k < 32 * j + 32; ++k) {
            const int q = int(rng() & 255) - 128;
            image[k] = uint8_t(q);
            in.wu[k] = to_bf16(from_f16(scale) * float(q));
        }
    }
    auto* const plane = dalloc<uint8_t>(image.size());
    struct Cleanup {
        uint8_t* p;
        ~Cleanup() { (void) cudaFree(p); strata::prefill::set_act_f16(false); }
    } cleanup{plane};
    strata::prefill::set_act_f16(f16);
    if (!ck(cudaMemcpy(plane, image.data(), image.size(), cudaMemcpyHostToDevice), "planar")) return 1;
    strata::kernels::hc_exact_q8_to_bf16(plane, in.d_wu, elems, st);
    std::vector<uint16_t> restored(elems);
    if (!ck(cudaStreamSynchronize(st), "restore") ||
        !ck(cudaMemcpy(restored.data(), in.d_wu, elems * 2, cudaMemcpyDeviceToHost), "BF16") ||
        restored != in.wu) return 1;
    auto run = [&](const uint8_t* p, int64_t t, bool omit) {
        return strata::prefill::gr_upmix_exact_q8(in.d_lo16, p, in.d_R, in.d_rs, in.d_w,
                                                  omit ? nullptr : got.mixed, got.bf, got.h, t, st);
    };
    if (run(nullptr, 1, false) || run(plane + 1, 1, false) || run(plane, 0, false)) return 1;
    for (int64_t t : {1, 15, 16, 17, 255, 256, 257, 513, 1023, 1024, 1025, 2049, 4099, 8192}) {
        if (t > limit) continue;
        const size_t n = size_t(t) * N;
        const bool omit = (t == 257 || t == 2049 || t == 4099);
        auto poison = [&](Outputs& o, int byte) {
            return ck(cudaMemsetAsync(o.mixed, byte, (n + N) * 4, st), "mixed") &&
                   ck(cudaMemsetAsync(o.bf, byte, (n + N) * 2, st), "mixed16") &&
                   ck(cudaMemsetAsync(o.h, byte, (n + N) * 2, st), "mixed_h");
        };
        if (!poison(ref, 0xff) || !poison(got, 0xa5) ||
            !strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w,
                                      ref.mixed, ref.bf, ref.h, t, st) ||
            !run(plane, t, omit) || !ck(cudaStreamSynchronize(st), "upmix") ||
            !same_images(ref.mixed, got.mixed, n, !omit, "mixed") ||
            !same_images(ref.bf, got.bf, n, true, "mixed16") ||
            !same_images(ref.h, got.h, n, true, "mixed_h")) {
            std::printf("FAIL exact Q8 T=%lld F16=%d omit=%d\n", (long long)t, f16, omit);
            return 1;
        }
        if (omit) {
            // The original BF16-W S23 caller now also omits FP32 on Swift
            // streamed/staged MoE. Check that independently of Q8 restore.
            if (!poison(got, 0xa5) ||
                !strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w,
                                          nullptr, got.bf, got.h, t, st) ||
                !ck(cudaStreamSynchronize(st), "narrow upmix") ||
                !same_images(ref.mixed, got.mixed, n, false, "mixed") ||
                !same_images(ref.bf, got.bf, n, true, "mixed16") ||
                !same_images(ref.h, got.h, n, true, "mixed_h")) {
                std::printf("FAIL mixed-image S23 T=%lld F16=%d\n", (long long)t, f16);
                return 1;
            }
        }
    }
    std::printf("S23 vs planar: bitwise, including narrow images, T<=%lld F16=%d\n", (long long)limit, f16);
    return 0;
}
#endif

// mixed[t][d] in FP64 from the same BF16 inputs (the exact result both GPU paths round)
double exact_mixed(const Inputs& in, int64_t t, int d) {
    double s = 0.0;
    for (int c = 0; c < HC; ++c) {
        double g = 0.0;
        const int j = c * N + d;
        for (int k = 0; k < LR; ++k)
            g += (double) (in.f16 ? from_f16(in.lo16[(size_t) t * LR + k]) : from_bf16(in.lo16[(size_t) t * LR + k])) *
                 (double) from_bf16(in.wu[(size_t) j * LR + k]);
        const double x = (double) in.R[(size_t) t * D + j] * in.rs[(size_t) t * HC + c] * in.w[j];
        s += x / (1.0 + std::exp(-g));
    }
    return s / HC;
}

// f16 (HIP only): the FP16 prompt path, as Prefill::init sets it up (Gemm::set_f16_io + set_act_f16): lo16 holds FP16 bits, the pair's
// GEMM writes FP16-rounded outputs, gr_upmix runs its FP16 matrix-core variant; the bound against the pair is the FP16 output rounding.
int check(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T, uint32_t seed, bool f16 = false) {
    if (f16) { gm.set_f16_io(true); strata::prefill::set_act_f16(true); }
    struct Reset {
        bool on;
        strata::prefill::Gemm& g;
        ~Reset() { if (on) { g.set_f16_io(false); strata::prefill::set_act_f16(false); } }
    } reset{f16, gm};
    Inputs in(T, seed, f16);
    Outputs ref(T), got(T);
    gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
    strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, ref.mixed, ref.bf, T, st, ref.h);
    if (!strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, got.mixed, got.bf, got.h, T, st)) {
        std::printf("FAIL T=%lld: gr_upmix refused (needs CUDA sm_80+)\n", (long long) T);
        return 1;
    }
    if (!ck(cudaStreamSynchronize(st), "run")) return 1;
    const size_t n = (size_t) T * N;
    std::vector<float> a(n), b(n);
    std::vector<uint16_t> abf(n), bbf(n), ah(n), bh(n);
    if (!ck(cudaMemcpy(a.data(), ref.mixed, n * 4, cudaMemcpyDeviceToHost), "download ref.mixed") ||
        !ck(cudaMemcpy(b.data(), got.mixed, n * 4, cudaMemcpyDeviceToHost), "download got.mixed") ||
        !ck(cudaMemcpy(abf.data(), ref.bf, n * 2, cudaMemcpyDeviceToHost), "download ref.bf") ||
        !ck(cudaMemcpy(bbf.data(), got.bf, n * 2, cudaMemcpyDeviceToHost), "download got.bf") ||
        !ck(cudaMemcpy(ah.data(), ref.h, n * 2, cudaMemcpyDeviceToHost), "download ref.h") ||
        !ck(cudaMemcpy(bh.data(), got.h, n * 2, cudaMemcpyDeviceToHost), "download got.h"))
        return 1;
    double md = 0, mv = 0;
    size_t bf_diff = 0, h_diff = 0, bit_diff = 0, nonfinite = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(b[i])) ++nonfinite;
        md = std::max(md, (double) std::fabs(a[i] - b[i]));
        mv = std::max(mv, (double) std::fabs(a[i]));
        bf_diff += abf[i] != bbf[i];
        h_diff += ah[i] != bh[i];
        bit_diff += std::memcmp(&a[i], &b[i], 4) != 0;
    }
    // FP64 on sampled tokens: each path's max |error| / max |value|
    std::mt19937 g(seed ^ 0x5a5a);
    const int samples = (int) std::min<int64_t>(T, 24);
    double ea = 0, eb = 0, ev = 0;
    for (int i = 0; i < samples; ++i) {
        const int64_t t = T <= 24 ? i : (int64_t) (g() % (uint32_t) T);
        for (int d = 0; d < N; d += 37) {
            const double x = exact_mixed(in, t, d);
            ea = std::max(ea, std::fabs(a[(size_t) t * N + d] - x));
            eb = std::max(eb, std::fabs(b[(size_t) t * N + d] - x));
            ev = std::max(ev, std::fabs(x));
        }
    }
    const double rel = md / std::max(mv, 1e-30);
    const bool bad = nonfinite != 0 || rel > (f16 ? 2e-3 : 1e-5) || eb > 2.0 * ea + 1e-6 * ev;
    std::printf("%s %sT=%-6lld %s mixed max |diff| / max |value| %.2e, BF16 / FP16 images differing %.4f%% / %.4f%%; "
                "vs FP64 (sampled): cuBLAS + mix %.2e, fused %.2e\n", bad ? "FAIL" : "ok  ", f16 ? "FP16 io " : "", (long long) T,
                bit_diff == 0 && bf_diff == 0 && h_diff == 0 ? "bitwise " : "        ", rel,
                100.0 * (double) bf_diff / (double) std::max<size_t>(n, 1), 100.0 * (double) h_diff / (double) std::max<size_t>(n, 1),
                ea / std::max(ev, 1e-30), eb / std::max(ev, 1e-30));
    return bad ? 1 : 0;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

void bench(strata::prefill::Gemm& gm, cudaStream_t st, float* gated, int64_t T) {
    Inputs in(T, 7);
    Outputs o(T);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (!ck(cudaEventCreate(&e0), "event e0") || !ck(cudaEventCreate(&e1), "event e1")) {
        (void) cudaEventDestroy(e0); (void) cudaEventDestroy(e1);
        return;
    }
    std::vector<float> tp, tg, tm, tf;
    for (int i = 0; i < 23; ++i) {
        const bool fused_first = i & 1;   // alternate which runs first
        for (int k = 0; k < 2; ++k) {
            if ((k == 0) == fused_first) {
                if (!ck(cudaEventRecord(e0, st), "event e0")) break;
                strata::prefill::gr_upmix(in.d_lo16, in.d_wu, in.d_R, in.d_rs, in.d_w, o.mixed, o.bf, o.h, T, st);
                if (!ck(cudaEventRecord(e1, st), "event e1") || !ck(cudaEventSynchronize(e1), "event sync")) break;
                float ms = 0.0f;
                if (!ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed")) break;
                if (i >= 3) tf.push_back(ms);
            } else {
                cudaEvent_t em = nullptr;
                if (!ck(cudaEventCreate(&em), "event em")) break;
                const bool ok_rec = ck(cudaEventRecord(e0, st), "event e0");
                if (ok_rec) {
                    gm.bf16(in.d_lo16, in.d_wu, gated, T, D, LR);
                    if (ck(cudaEventRecord(em, st), "event em")) {
                        strata::prefill::gr_mix_r(in.d_R, in.d_rs, in.d_w, gated, o.mixed, o.bf, T, st, o.h);
                        float ms = 0.0f, msg = 0.0f;
                        if (ck(cudaEventRecord(e1, st), "event e1") && ck(cudaEventSynchronize(e1), "event sync") &&
                            ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed") && ck(cudaEventElapsedTime(&msg, e0, em), "elapsed g")) {
                            if (i >= 3) { tp.push_back(ms); tg.push_back(msg); tm.push_back(ms - msg); }
                        }
                    }
                }
                (void) cudaEventDestroy(em);
            }
        }
    }
    if (!tp.empty() && !tf.empty()) {
        const float p = median(tp), f = median(tf);
        const double f_safe = f > 0.0f ? (double) f : 1e-9;
        // the fused kernel's bytes: R and the outputs (FP32 + 3 x 16-bit), lo16 and w_up once
        const double bytes = (double) T * D * 4 + (double) T * N * (4 + 6) + (double) T * LR * 2 + (double) D * LR * 2;
        std::printf("  T=%-6lld default pair %.3f ms (up GEMM %.3f + gr_mix_r %.3f) | fused %.3f ms: %.2fx  "
                    "(fused: %.0f GB/s of its bytes, %.0f TFLOPS of its GEMM)\n", (long long) T, p, median(tg), median(tm),
                    f, p / f_safe, bytes / f_safe / 1e6, 2.0 * T * D * LR / f_safe / 1e9);
    }
    (void) cudaEventDestroy(e0);
    (void) cudaEventDestroy(e1);
}

}  // namespace

int main(int argc, char** argv) {
    {   // the fused read is sm_80+ (cp.async, BF16 mma): an older card has nothing to compare
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
            std::printf("gr_upmix_parity: no CUDA device, skipped\n");
            return 77;
        }
#if defined(__HIPCC__)
        cudaDeviceProp prop;   // HIP: the gfx11 matrix-core kernel (gr_upmix refuses every other architecture)
        if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess || !strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName)) {
            std::printf("gr_upmix_parity: not a gfx11 device, skipped\n");
            return 77;
        }
#else
        if (major < 8) { std::printf("gr_upmix_parity: sm_%d0, the fused read needs sm_80+: skipped\n", major); return 77; }
#endif
    }
    bool do_bench = false, exact_q8 = false;
    int64_t Tmax = 32768;   // --max-t N: smaller sizes only (an iGPU that shares its memory: 2,048 tokens need about 0.4 GB)
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") do_bench = true;
        else if (std::string(argv[i]) == "--exact-q8") exact_q8 = true;
        else if (std::string(argv[i]) == "--max-t" && i + 1 < argc) {
            errno = 0;
            char* end = nullptr;
            const char* arg = argv[++i];
            const long long v = std::strtoll(arg, &end, 10);
            if (errno == ERANGE || end == arg || *end != '\0' || v <= 0) {
                std::printf("FAIL: invalid --max-t '%s'\n", arg);
                return 2;
            }
            Tmax = v;
        }
    }
    cudaStream_t st = nullptr;
    if (!ck(cudaStreamCreate(&st), "stream")) return 1;
    if (exact_q8) {
#if defined(STRATA_USE_HIP) && defined(__linux__)
        int dev = 0;
        cudaDeviceProp prop{};
        if (N != 2048 || HC != 4 || LR != 256 || cudaGetDevice(&dev) != cudaSuccess ||
            cudaGetDeviceProperties(&prop, dev) != cudaSuccess ||
            !strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
        if (Tmax < 1025 || do_bench) return 1;
        const auto limit = std::min<int64_t>(8192, Tmax);
        return check_compact(st, limit, false) + check_compact(st, limit, true);
#else
        return 77;
#endif
    }
    strata::prefill::Gemm gm;
    std::string err;
    if (!gm.init(st, (int64_t) D * LR, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    float* gated = dalloc<float>((size_t) Tmax * D);
    int fails = 0;
    uint32_t seed = 101;
    for (const int64_t T : {1, 7, 16, 31, 32, 33, 48, 63, 64, 65, 96, 126, 127, 128, 129, 600, 1000, 2048, 4099, 8192, 32768}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++); }
#if defined(__HIPCC__)
    // the FP16 prompt path (STRATA_HIP_PROMPT_F16=1): the up-mix reads FP16 images (it read them as BF16 before; the FP64 column is the arbiter)
    for (const int64_t T : {33, 128, 600, 2048, 4099, 8192}) { if (T <= Tmax) fails += check(gm, st, gated, T, seed++, true); }
#endif
    if (do_bench) {
        std::printf("--bench: the hyper-connection read's up projection + mix (medians of 20 alternating runs)\n");
        for (const int64_t T : {2048, 8192, 32768}) { if (T <= Tmax) bench(gm, st, gated, T); }
    }
    (void) cudaFree(gated);
    (void) cudaStreamDestroy(st);
    std::printf("gr_upmix_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
