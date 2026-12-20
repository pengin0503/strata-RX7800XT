// src/prefill/gdn_rec_parity.cu - the prompt path's DeltaNet recurrence, bit for bit and timed.
//
// src/prefill/kernels.cu runs gdn_rec_kh_kernel (the three value heads that share a key head in one thread, the
// inputs staged in blocks of 8 tokens) on CUDA sm_80+ cards that hold all 64 of its blocks at once, and
// gdn_rec_cols_pipe_kernel elsewhere and with STRATA_GDN_KEYHEAD=0.  Both are copied below verbatim, with the output
// norm (gdn_out_norm_kernel) and the norm as it was before, which also stored the normalized value in FP32 although
// nothing reads it.  The two recurrences do the same arithmetic in the same order per value head and column, so the
// output, the state after it and the FP16 output must be the same bits.  STRATA_GDN_CHUNKED=1's recurrence in chunks
// (copied below too) sums in another order: it must stay within 1e-4 of gdn_rec_kh_kernel (largest |difference| over
// largest |value|, the output and the state), also at T = 8192 and 32768; up to 8192 both are also measured against
// the recurrence in FP64.  STRATA_GDN_TC=1's tensor-core scan (gdn_tc.cuh, included below) is held to the same 1e-4,
// also on stress inputs (the state 100x smaller, 50x larger or zero, v 50x larger, slow gates, coherent keys).
//
// Synthetic inputs of the model's shape (q/k L2-normalized per key head as gdn_l2_kernel leaves them), no model.
//   gdn_rec_parity            the bit checks (T from 1 to 4099, a non-zero state as after an earlier chunk)
//   gdn_rec_parity --long     and the tensor-core scan at T = 51820 (needs ~7 GB)
//   gdn_rec_parity --selftest-frag   the tensor-core scan's fragment helpers alone, one warp each, against FP64
//   gdn_rec_parity --bench-tc the tensor-core series alone (gdn_rec_kh_kernel and the scan alternating, nothing else:
//                             for A / B runs of two builds back to back)
//   gdn_rec_parity --bench    and the timings at T = 2048, 8192 and 32768 (one layer, all 48 value heads); the two
//                             variants' launches alternate, since a card under load steps its clock down after a
//                             fraction of a second (see native_grouped_parity); then both at 1 to 6 blocks per
//                             SM, as on cards with more or fewer SMs (scale), and both with the engine's grids on
//                             32 to all of this card's SMs, the others held by a sleeping kernel (fewer_sms)
// Supports AMD RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) and NVIDIA CUDA (sm_86 / sm_80+).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../../include/strata/core/hip_wave32_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

namespace {

#include "gdn_rec_parity_kernels.cuh"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "gdn_rec_parity requires Wave32 (gfx1101)");
#endif

#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
using hipError_t = cudaError_t;
using hipStream_t = cudaStream_t;
using hipEvent_t = cudaEvent_t;
using hipFuncAttributes = cudaFuncAttributes;
#define hipSuccess cudaSuccess
#define hipErrorNotSupported cudaErrorNotSupported
#define hipErrorNotReady cudaErrorNotReady
#define hipErrorNoDevice cudaErrorNoDevice
#define hipStreamNonBlocking cudaStreamNonBlocking
#define hipEventDisableTiming cudaEventDisableTiming
#define hipMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define hipMemcpyHostToDevice cudaMemcpyHostToDevice
#define hipMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define hipFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#define hipMalloc cudaMalloc
#define hipFree cudaFree
#define hipMemset cudaMemset
#define hipMemsetAsync cudaMemsetAsync
#define hipMemcpy cudaMemcpy
#define hipMemcpyAsync cudaMemcpyAsync
#define hipDeviceSynchronize cudaDeviceSynchronize
#define hipStreamCreateWithFlags cudaStreamCreateWithFlags
#define hipStreamDestroy cudaStreamDestroy
#define hipStreamSynchronize cudaStreamSynchronize
#define hipStreamQuery cudaStreamQuery
#define hipStreamWaitEvent cudaStreamWaitEvent
#define hipEventCreate cudaEventCreate
#define hipEventCreateWithFlags cudaEventCreateWithFlags
#define hipEventDestroy cudaEventDestroy
#define hipEventRecord cudaEventRecord
#define hipEventSynchronize cudaEventSynchronize
#define hipEventElapsedTime cudaEventElapsedTime
#define hipGetDevice cudaGetDevice
#define hipGetLastError cudaGetLastError
#define hipFuncSetAttribute cudaFuncSetAttribute
#define hipFuncGetAttributes cudaFuncGetAttributes
#define hipOccupancyMaxActiveBlocksPerMultiprocessor cudaOccupancyMaxActiveBlocksPerMultiprocessor
#endif

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(hipMalloc((void**) &p, n * sizeof(T) + 16), "hipMalloc");
    return p;
}
hipStream_t default_work_stream() {
    static hipStream_t st = [] {
        hipStream_t s = nullptr;
        ck(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "hipStreamCreateWithFlags");
        return s;
    }();
    return st;
}
unsigned long long diff_words(const void* a, const void* b, size_t bytes, hipStream_t s = nullptr) {
    static unsigned long long* d = dalloc<unsigned long long>(1);
    if (!s) s = default_work_stream();
    ck(hipMemsetAsync(d, 0, sizeof(*d), s), "memset");
    count_diff<<<1024, 256, 0, s>>>((const uint32_t*) a, (const uint32_t*) b, (int64_t) (bytes / 4), d);
    unsigned long long h = 0;
    ck(hipMemcpyAsync(&h, d, sizeof(h), hipMemcpyDeviceToHost, s), "diff");
    ck(hipStreamSynchronize(s), "diff sync");
    return h;
}

// The model's shapes with gaussian values; the defaults are the bit checks' inputs (the state as after an earlier
// chunk, scale 0.05).  The others stress the tensor-core scan's f16 range handling: the state 100x smaller, 50x larger
// or zero (a fresh conversation), v 50x larger, slow gates, coherent keys.
struct Inputs {
    int64_t T = 0;
    float *h = nullptr, *gate = nullptr, *beta = nullptr, *z = nullptr, *gamma = nullptr, *state0 = nullptr;
    explicit Inputs(int64_t t, uint64_t seed, float state_scale = 0.05f, float v_scale = 1.0f, bool slow_gates = false,
                    bool coherent_keys = false)
        : T(t) {
        h = dalloc<float>((size_t) T * C);
        gate = dalloc<float>((size_t) T * HV);
        beta = dalloc<float>((size_t) T * HV);
        z = dalloc<float>((size_t) T * HV * S);
        gamma = dalloc<float>(S);
        state0 = dalloc<float>((size_t) S * HV * S);
        hipStream_t s = default_work_stream();
        fill_gauss<<<4096, 256, 0, s>>>(h, T * C, 1.0f, seed);
        if (coherent_keys) coherent_k<<<dim3(HK, (unsigned) T), S, 0, s>>>(h, seed + 5);
        l2_rows<<<dim3(2 * HK, (unsigned) T), S, 0, s>>>(h, 1e-6f);
        if (v_scale != 1.0f) scale_v<<<4096, 256, 0, s>>>(h, T, v_scale);
        fill_gates<<<1024, 256, 0, s>>>(gate, beta, T * HV, seed + 1, slow_gates);
        fill_gauss<<<4096, 256, 0, s>>>(z, T * HV * S, 1.0f, seed + 2);
        fill_gauss<<<1, 128, 0, s>>>(gamma, S, 0.1f, seed + 3, 1.0f);
        fill_gauss<<<1024, 256, 0, s>>>(state0, (int64_t) S * HV * S, state_scale, seed + 4);
        ck(hipStreamSynchronize(s), "inputs");
    }
    Inputs(const Inputs&) = delete;
    Inputs& operator=(const Inputs&) = delete;
    ~Inputs() { (void) hipFree(h); (void) hipFree(gate); (void) hipFree(beta); (void) hipFree(z); (void) hipFree(gamma); (void) hipFree(state0); }
};

enum Rec { kBefore, kKeyHead, kRecCount };
void run_rec(Rec v, float* state, const Inputs& in, float* oc, hipStream_t s = 0) {
    if (v == kBefore)
        gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, s>>>(state, in.h, in.gate, in.beta, oc, in.T);
    else
        gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG), 0, s>>>(state, in.h, in.gate, in.beta, oc, in.T);
}

int check_bits(int64_t T, uint64_t seed) {
    Inputs in(T, seed);
    const size_t st = (size_t) S * HV * S, oc_n = (size_t) T * HV * S;
    float* state[kRecCount];
    float* oc[kRecCount];
    for (int v = 0; v < kRecCount; ++v) {
        state[v] = dalloc<float>(st);
        oc[v] = dalloc<float>(oc_n);
        ck(hipMemcpy(state[v], in.state0, st * 4, hipMemcpyDeviceToDevice), "state copy");
        run_rec((Rec) v, state[v], in, oc[v]);
    }
    ck(hipDeviceSynchronize(), "recurrence");
    int fails = 0;
    const unsigned long long d_oc = diff_words(oc[kBefore], oc[kKeyHead], oc_n * 4),
                             d_st = diff_words(state[kBefore], state[kKeyHead], st * 4);
    if (d_oc || d_st) {
        std::printf("FAIL T=%lld recurrence: %llu of %zu outputs and %llu of %zu state values differ\n", (long long) T,
                    d_oc, oc_n, d_st, st);
        ++fails;
    }
    // the output norm: before (in place, with the FP32 store) against now (the FP16 store only), on the same output
    uint16_t* y16a = dalloc<uint16_t>(oc_n);
    uint16_t* y16b = dalloc<uint16_t>(oc_n);
    float* yb = dalloc<float>(oc_n);
    ck(hipMemcpy(yb, oc[kBefore], oc_n * 4, hipMemcpyDeviceToDevice), "y copy");
    gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, 1e-6f, yb, y16b);
    gdn_out_norm_old_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, 1e-6f, oc[kBefore], y16a);
    ck(hipDeviceSynchronize(), "norm");
    const unsigned long long d16 = diff_words(y16a, y16b, oc_n * 2);
    if (d16) {
        std::printf("FAIL T=%lld output norm: %llu of %zu FP16 pairs differ\n", (long long) T, d16, oc_n / 2);
        ++fails;
    }
    std::printf("T=%-6lld %s\n", (long long) T, fails ? "DIFFERENT" : "the same bits (output, state, FP16 output)");
    for (int v = 0; v < kRecCount; ++v) { hipFree(state[v]); hipFree(oc[v]); }
    hipFree(y16a); hipFree(y16b); hipFree(yb);
    return fails;
}

// The chunked recurrence against gdn_rec_kh_kernel (other bits: the largest |difference| over the largest |value|, the
// output and the state after the chunk); a failure above 1e-4 (FP32 sums in another order stay near 1e-6).
template <typename RefT, bool RefIsFirst>
double max_rel_impl(const float* a, const RefT* b, size_t n) {
    thread_local std::vector<float> x;
    thread_local std::vector<RefT> y;
    if (x.size() < n) x.resize(n);
    if (y.size() < n) y.resize(n);
    hipStream_t s = default_work_stream();
    ck(hipMemcpyAsync(x.data(), a, n * sizeof(float), hipMemcpyDeviceToHost, s), "copy");
    ck(hipMemcpyAsync(y.data(), b, n * sizeof(RefT), hipMemcpyDeviceToHost, s), "copy");
    ck(hipStreamSynchronize(s), "copy sync");
    double md = 0.0, mv = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) x[i] - (double) y[i]);
        const double v = std::fabs(RefIsFirst ? (double) x[i] : (double) y[i]);
        if (std::isnan(d) || d > md) md = d;
        if (std::isnan(v) || v > mv) mv = v;
    }
    return mv > 0.0 ? md / mv : md;
}
double max_rel(const float* a, const float* b, size_t n) { return max_rel_impl<float, true>(a, b, n); }
double max_rel_f64(const float* a, const double* ref, size_t n) { return max_rel_impl<double, false>(a, ref, n); }
// a recurrence of gdn_rec_chunked's shape (the FP32 chunked pair, the tensor-core scan) on the inputs given
using RecLaunch = hipError_t (*)(float*, const float*, const float*, const float*, float*, int64_t, hipStream_t);
int check_variant(const Inputs& in, const char* label, RecLaunch launch, const char* needs) {
    const int64_t T = in.T;
    const size_t st = (size_t) S * HV * S, oc_n = (size_t) T * HV * S;
    float* s0 = dalloc<float>(st);
    float* s1 = dalloc<float>(st);
    float* o0 = dalloc<float>(oc_n);
    float* o1 = dalloc<float>(oc_n);
    ck(hipMemcpy(s0, in.state0, st * 4, hipMemcpyDeviceToDevice), "state copy");
    ck(hipMemcpy(s1, in.state0, st * 4, hipMemcpyDeviceToDevice), "state copy");
    gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG)>>>(s0, in.h, in.gate, in.beta, o0, in.T);
    const hipError_t e = launch(s1, in.h, in.gate, in.beta, o1, in.T, 0);
    if (e == hipErrorNotSupported) {
        std::printf("     T=%-6lld %s: not on this card (%s)\n", (long long) T, label, needs);
        hipFree(s0); hipFree(s1); hipFree(o0); hipFree(o1);
        return 0;
    }
    ck(e, label);
    ck(hipDeviceSynchronize(), label);
    const double eo = max_rel(o0, o1, oc_n), es = max_rel(s0, s1, st);
    const bool bad = !(eo < 1e-4) || !(es < 1e-4);
    std::printf("%s T=%-6lld %s: output %.2e, state %.2e (max |diff| / max |value|)\n", bad ? "FAIL" : "    ",
                (long long) T, label, eo, es);
    if (T <= 8192) {   // both against FP64 (its output: 8 bytes a value, so not at 32K)
        double* sd = dalloc<double>(st);
        double* od = dalloc<double>(oc_n);
        to_f64<<<1024, 256>>>(in.state0, sd, (int64_t) st);
        gdn_rec_f64_kernel<<<HV, S>>>(sd, in.h, in.gate, in.beta, od, in.T);
        ck(hipDeviceSynchronize(), "FP64 run");
        std::printf("            against FP64: gdn_rec_kh_kernel output %.2e, state %.2e; this one output %.2e, state %.2e\n",
                    max_rel_f64(o0, od, oc_n), max_rel_f64(s0, sd, st), max_rel_f64(o1, od, oc_n), max_rel_f64(s1, sd, st));
        hipFree(sd); hipFree(od);
    }
    hipFree(s0); hipFree(s1); hipFree(o0); hipFree(o1);
    return bad ? 1 : 0;
}
int check_chunked(int64_t T, uint64_t seed) {
    Inputs in(T, seed);
    return check_variant(in, "chunked (STRATA_GDN_CHUNKED)", gdn_rec_chunked, "sm_80+, 128 SMs, 93.7 KB a block");
}
constexpr const char* kTcNeeds = "sm_80+, 48 SMs, 122 KB a block";
int check_tc(int64_t T, uint64_t seed) {
    Inputs in(T, seed);
    return check_variant(in, "tc (STRATA_GDN_TC=1)", gdn_rec_tc, kTcNeeds);
}
// the tensor-core scan on the stress inputs (Inputs): its f16 range handling has a case for each
int check_tc_stress(int64_t T, uint64_t seed) {
    struct Case { const char* label; float state_scale, v_scale; bool slow_gates, coherent_keys; };
    const Case cases[] = {{"tc (STRATA_GDN_TC=1), state0 x 0.01", 5e-4f, 1.0f, false, false},
                          {"tc (STRATA_GDN_TC=1), state0 x 50", 2.5f, 1.0f, false, false},
                          {"tc (STRATA_GDN_TC=1), state0 = 0", 0.0f, 1.0f, false, false},
                          {"tc (STRATA_GDN_TC=1), v x 50", 0.05f, 50.0f, false, false},
                          {"tc (STRATA_GDN_TC=1), slow gates", 0.05f, 1.0f, true, false},
                          {"tc (STRATA_GDN_TC=1), coherent keys", 0.05f, 1.0f, false, true}};
    int fails = 0;
    for (const Case& c : cases) {
        Inputs in(T, seed++, c.state_scale, c.v_scale, c.slow_gates, c.coherent_keys);
        fails += check_variant(in, c.label, gdn_rec_tc, kTcNeeds);
    }
    return fails;
}

int st_scale_exp(const std::vector<float>& m) {   // the prep's gtc_scale_exp on the host: max |m| into [2^14, 2^15)
    float mx = 0.0f;
    for (float x : m) { const float a = std::fabs(x); if (std::isnan(a) || a > mx) mx = a; }
    if (mx == 0.0f) return 0;
    int e = 0;
    std::frexp(mx, &e);   // mx = f 2^e, f in [0.5, 1): floor(log2 mx) = e - 1
    e = 14 - (e - 1);
    return e < -40 ? -40 : (e > 40 ? 40 : e);
}
struct StRng {   // xorshift64, host side
    uint64_t s;
    explicit StRng(uint64_t seed) : s(seed) {}
    float uni() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return ((float) (s >> 40) + 0.5f) / 16777216.0f; }
    float gauss() { return std::sqrt(-2.0f * std::log(uni())) * std::cos(6.2831853f * uni()); }
    float logmag(float lo, float hi) { return (uni() < 0.5f ? -1.0f : 1.0f) * std::pow(10.0f, lo + (hi - lo) * uni()); }
};
float* st_upload(const std::vector<float>& v) {
    float* d = dalloc<float>(v.size());
    ck(hipMemcpy(d, v.data(), v.size() * 4, hipMemcpyHostToDevice), "upload");
    return d;
}
std::vector<float> st_download(const float* d, size_t n) {
    std::vector<float> v(n);
    ck(hipDeviceSynchronize(), "self-test kernel");
    ck(hipMemcpy(v.data(), d, n * 4, hipMemcpyDeviceToHost), "download");
    return v;
}
double st_max_rel(const std::vector<float>& got, const std::vector<double>& ref) {
    double md = 0.0, mv = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        const double v = std::fabs(ref[i]);
        if (std::isnan(d) || d > md) md = d;
        if (std::isnan(v) || v > mv) mv = v;
    }
    return mv > 0.0 ? md / mv : md;
}
int selftest_frag() {
#if defined(__HIPCC__)
    std::printf("--selftest-frag: CUDA tensor-core fragment helpers are not built under HIP (skipped)\n");
    return 0;
#else
    std::printf("--selftest-frag: the tensor-core scan's fragment helpers, one warp each\n");
    int fails = 0;
    StRng rng(0x5e1f7e57ULL);
    auto unit_rows = [&](std::vector<float>& k, int rows, int cols) {   // gaussian rows, L2-normalized
        for (int t = 0; t < rows; ++t) {
            double ss = 0.0;
            for (int r = 0; r < cols; ++r) { k[t * cols + r] = rng.gauss(); ss += (double) k[t * cols + r] * k[t * cols + r]; }
            for (int r = 0; r < cols; ++r) k[t * cols + r] = (float) (k[t * cols + r] / std::sqrt(ss));
        }
    };
    {   // (b) X^T = S^T K^T: f16x3 with the state's 2^es and k's 2^8, B by ldmatrix
        std::vector<float> a(16 * S), k(GCH * S);
        for (float& x : a) x = rng.logmag(-3.0f, 2.0f);
        unit_rows(k, GCH, S);
        std::vector<double> ref(16 * GCH);
        for (int c = 0; c < 16; ++c)
            for (int i = 0; i < GCH; ++i) {
                double v = 0.0;
                for (int r = 0; r < S; ++r) v += (double) a[c * S + r] * k[i * S + r];
                ref[c * GCH + i] = v;
            }
        float* da = st_upload(a);
        float* dk = st_upload(k);
        float* dout = dalloc<float>(16 * GCH);
        st_state_kernel<<<1, 32>>>(da, dk, dout);
        const double rel = st_max_rel(st_download(dout, 16 * GCH), ref);
        const bool bad = !(rel <= 2e-6);
        std::printf("  (b) X^T = S^T K^T (16x128 . 128x32, f16x3, 2^es 2^8, ldmatrix): max |diff| / max |ref| %.2e  %s\n", rel, bad ? "FAIL" : "ok");
        fails += bad;
        hipFree(da); hipFree(dk); hipFree(dout);
    }
    {   // (c) S^T = eL S^T + Dd^T K: ldmatrix.trans, 2^ed, the accumulator scaled before and after
        std::vector<float> s0(16 * S), dd(16 * GCH), k(GCH * S);
        for (float& x : s0) x = rng.logmag(-3.0f, 2.0f);
        for (float& x : dd) x = rng.logmag(-3.0f, 2.0f);
        unit_rows(k, GCH, S);
        const float eL = 0.25f + 0.75f * rng.uni();
        std::vector<double> ref(16 * S);
        for (int c = 0; c < 16; ++c)
            for (int r = 0; r < S; ++r) {
                double v = (double) eL * s0[c * S + r];
                for (int i = 0; i < GCH; ++i) v += (double) dd[c * GCH + i] * k[i * S + r];
                ref[c * S + r] = v;
            }
        float* ds = st_upload(s0);
        float* dd_ = st_upload(dd);
        float* dk = st_upload(k);
        float* dout = dalloc<float>(16 * S);
        st_update_kernel<<<1, 32>>>(ds, dd_, dk, eL, dout);
        const double rel = st_max_rel(st_download(dout, 16 * S), ref);
        const bool bad = !(rel <= 2e-6);
        std::printf("  (c) S^T = eL S^T + Dd^T K (16x32 . 32x128, f16x3, ldmatrix.trans, 2^ed pre / post scale): %.2e  %s\n", rel, bad ? "FAIL" : "ok");
        fails += bad;
        hipFree(ds); hipFree(dd_); hipFree(dk); hipFree(dout);
    }
    {   // (d) D^T = Y^T T^T on f16x3 through gtc_prod_dt, a full random T of wide range with the prep's 2^et
        std::vector<float> y(16 * GCH), t(GCH * GCH);
        for (float& x : y) x = rng.logmag(-3.0f, 2.0f);
        for (float& x : t) x = rng.logmag(-2.0f, 3.0f);
        std::vector<double> ref(16 * GCH);
        for (int c = 0; c < 16; ++c)
            for (int i = 0; i < GCH; ++i) {
                double v = 0.0;
                for (int ip = 0; ip < GCH; ++ip) v += (double) y[c * GCH + ip] * t[i * GCH + ip];
                ref[c * GCH + i] = v;
            }
        float* dy = st_upload(y);
        float* dt_ = st_upload(t);
        float* dout = dalloc<float>(16 * GCH);
        st_dt_kernel<false><<<1, 32>>>(dy, dt_, st_scale_exp(t), dout);
        const double rel = st_max_rel(st_download(dout, 16 * GCH), ref);
        const bool bad = !(rel <= 2e-6);
        std::printf("  (d) D^T = Y^T T^T (16x32 . 32x32, f16x3, Y x 2^ey, T x 2^et): %.2e  %s\n", rel, bad ? "FAIL" : "ok");
        fails += bad;
        hipFree(dy); hipFree(dt_); hipFree(dout);
    }
    {   // (e) the triangle-skipped tile sets against the full ones: T unit lower triangular, P lower triangular
        std::vector<float> y(16 * GCH), t(GCH * GCH), d(16 * GCH), p(GCH * GCH);
        for (float& x : y) x = rng.logmag(-3.0f, 2.0f);
        for (float& x : d) x = rng.logmag(-3.0f, 2.0f);
        for (int i = 0; i < GCH; ++i)
            for (int j = 0; j < GCH; ++j) {
                t[i * GCH + j] = j < i ? rng.logmag(-2.0f, 3.0f) : (j == i ? 1.0f : 0.0f);
                p[i * GCH + j] = j <= i ? 2.0f * rng.uni() - 1.0f : 0.0f;
            }
        std::vector<double> ref_d(16 * GCH), ref_o(16 * GCH);
        for (int c = 0; c < 16; ++c)
            for (int i = 0; i < GCH; ++i) {
                double v = 0.0, w = 0.0;
                for (int ip = 0; ip < GCH; ++ip) { v += (double) y[c * GCH + ip] * t[i * GCH + ip]; w += (double) d[c * GCH + ip] * p[i * GCH + ip]; }
                ref_d[c * GCH + i] = v;
                ref_o[c * GCH + i] = w;
            }
        float* dy = st_upload(y);
        float* dt_ = st_upload(t);
        float* dd_ = st_upload(d);
        float* dp = st_upload(p);
        float* full = dalloc<float>(16 * GCH);
        float* skip = dalloc<float>(16 * GCH);
        st_dt_kernel<false><<<1, 32>>>(dy, dt_, st_scale_exp(t), full);
        st_dt_kernel<true><<<1, 32>>>(dy, dt_, st_scale_exp(t), skip);
        const std::vector<float> f1 = st_download(full, 16 * GCH), s1 = st_download(skip, 16 * GCH);
        const unsigned long long diff1 = std::memcmp(f1.data(), s1.data(), 16 * GCH * 4) != 0 ? diff_words(full, skip, 16 * GCH * 4) : 0;
        const double rel1 = st_max_rel(s1, ref_d);
        st_dt_kernel<false><<<1, 32>>>(dd_, dp, 8, full);
        st_dt_kernel<true><<<1, 32>>>(dd_, dp, 8, skip);
        const std::vector<float> f2 = st_download(full, 16 * GCH), s2 = st_download(skip, 16 * GCH);
        const unsigned long long diff2 = std::memcmp(f2.data(), s2.data(), 16 * GCH * 4) != 0 ? diff_words(full, skip, 16 * GCH * 4) : 0;
        const double rel2 = st_max_rel(s2, ref_o);
        const bool bad = diff1 != 0 || diff2 != 0 || !(rel1 <= 2e-6) || !(rel2 <= 2e-6);
        std::printf("  (e) triangle skipping: D^T 10 of 16 tiles %llu words differ (vs FP64 %.2e), o^T 6 of 8 tiles %llu words differ (vs FP64 %.2e)  %s\n",
                    diff1, rel1, diff2, rel2, bad ? "FAIL" : "ok");
        fails += bad;
        hipFree(dy); hipFree(dt_); hipFree(dd_); hipFree(dp); hipFree(full); hipFree(skip);
    }
    std::printf("--selftest-frag: %d failures\n", fails);
    return fails;
#endif
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0f : v[v.size() / 2];
}

// tc_only (--bench-tc): the tensor-core series alone, for A / B runs of two builds back to back
void bench(int64_t T, bool tc_only = false) {
    Inputs in(T, 0xB3);
    const size_t st = (size_t) S * HV * S, oc_n = (size_t) T * HV * S;
    float* state = dalloc<float>(st);
    float* oc = dalloc<float>(oc_n);
    uint16_t* y16 = dalloc<uint16_t>(oc_n);
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "event");
    ck(hipEventCreate(&e1), "event");
    auto timed = [&](auto&& launch) {
        ck(hipMemcpy(state, in.state0, st * 4, hipMemcpyDeviceToDevice), "state");
        ck(hipEventRecord(e0), "event e0");
        launch();
        ck(hipEventRecord(e1), "event e1");
        ck(hipEventSynchronize(e1), "timed");
        float ms = 0.0f;
        ck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms;
    };
    const int warm = 3, rounds = T >= 16384 ? 10 : 20;
    auto run_alt = [&](std::vector<float> (&out)[2], auto&& fn0, auto&& fn1) {
        for (int i = 0; i < warm + rounds; ++i)
            for (int j = 0; j < 2; ++j) {
                const int v = (i + j) % 2;   // a different variant first in each round
                const float ms = timed([&] { if (v == 0) fn0(); else fn1(); });
                if (i >= warm) out[v].push_back(ms);
            }
    };
    std::vector<float> t_rec[2], t_norm[2], t_kc[2], t_tc[2];
    if (!tc_only) {
        run_alt(t_rec, [&] { run_rec(kBefore, state, in, oc); }, [&] { run_rec(kKeyHead, state, in, oc); });
        run_alt(t_norm,
                [&] { gdn_out_norm_old_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, 1e-6f, oc, y16); },
                [&] { gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S>>>(in.z, in.gamma, 1e-6f, oc, y16); });
    }
    const bool can_chunk = !tc_only && gdn_rec_chunked(state, in.h, in.gate, in.beta, oc, in.T, 0) == hipSuccess &&
                           hipDeviceSynchronize() == hipSuccess;
    if (!can_chunk) (void) hipGetLastError();
    if (can_chunk)
        run_alt(t_kc,
                [&] { gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG)>>>(state, in.h, in.gate, in.beta, oc, in.T); },
                [&] { ck(gdn_rec_chunked(state, in.h, in.gate, in.beta, oc, in.T, 0), "chunked"); });
    const bool can_tc = gdn_rec_tc(state, in.h, in.gate, in.beta, oc, in.T, 0) == hipSuccess &&
                        hipDeviceSynchronize() == hipSuccess;
    if (!can_tc) (void) hipGetLastError();
    if (can_tc)
        run_alt(t_tc,
                [&] { gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG)>>>(state, in.h, in.gate, in.beta, oc, in.T); },
                [&] { ck(gdn_rec_tc(state, in.h, in.gate, in.beta, oc, in.T, 0), "tc"); });
    const float r0 = median(t_rec[kBefore]), r1 = median(t_rec[kKeyHead]), n0 = median(t_norm[0]), n1 = median(t_norm[1]);
    std::printf("  T = %lld tokens, one layer (48 value heads), medians of %d alternating runs:\n", (long long) T, rounds);
    if (tc_only) {
        const float kh = median(t_tc[0]), tc = median(t_tc[1]);
        std::printf("    recurrence, gdn_rec_kh_kernel                  %8.2f ms  (%.3f us per token)\n", kh, 1000.0f * kh / (float) T);
        std::printf("    recurrence, tensor-core chunked (STRATA_GDN_TC=1) %8.2f ms  (%.3f us per token)  %.2fx gdn_rec_kh_kernel\n",
                    tc, 1000.0f * tc / (float) T, kh / tc);
        hipEventDestroy(e0);
        hipEventDestroy(e1);
        hipFree(state); hipFree(oc); hipFree(y16);
        return;
    }
    std::printf("    recurrence, before (gdn_rec_cols_pipe_kernel)  %8.2f ms  (%.3f us per token)\n", r0,
                1000.0f * r0 / (float) T);
    std::printf("    recurrence, gdn_rec_kh_kernel                  %8.2f ms  (%.3f us per token)  %.2fx\n", r1,
                1000.0f * r1 / (float) T, r0 / r1);
    if (can_chunk) {
        const float kh = median(t_kc[0]), kc = median(t_kc[1]);
        std::printf("    recurrence, chunked (STRATA_GDN_CHUNKED=1)     %8.2f ms  (%.3f us per token)  %.2fx gdn_rec_kh_kernel\n",
                    kc, 1000.0f * kc / (float) T, kh / kc);
    }
    if (can_tc) {
        const float kh = median(t_tc[0]), tc = median(t_tc[1]);
        std::printf("    recurrence, tensor-core chunked (STRATA_GDN_TC=1) %8.2f ms  (%.3f us per token)  %.2fx gdn_rec_kh_kernel\n",
                    tc, 1000.0f * tc / (float) T, kh / tc);
    }
    std::printf("    output norm, before (FP32 and FP16 store)      %8.2f ms\n", n0);
    std::printf("    output norm, FP16 store only                   %8.2f ms  %.2fx\n", n1, n0 / n1);
    std::printf("    36 DeltaNet layers per %lld-token block: recurrence + norm %.0f ms -> %.0f ms (-%.0f ms)\n",
                (long long) T, 36.0f * (r0 + n0), 36.0f * (r1 + n1), 36.0f * (r0 + n0 - r1 - n1));
    hipEventDestroy(e0);
    hipEventDestroy(e1);
    hipFree(state); hipFree(oc); hipFree(y16);
}

// gdn_rec_kh_kernel against the chunked recurrence on short chunks (the chunked one's launches, host side included:
// the GPU is idle at each start), where kernels.cu's kGdnChunkedMin comes from
void chunked_sweep() {
    std::printf("  short chunks, gdn_rec_kh_kernel -> chunked (medians of 21 alternating runs):\n");
    for (const int64_t T : {32, 64, 96, 128, 192, 256, 512, 1024}) {
        Inputs in(T, 0xC5);
        const size_t st = (size_t) S * HV * S;
        float* state = dalloc<float>(st);
        float* oc = dalloc<float>((size_t) T * HV * S);
        hipEvent_t e0, e1;
        ck(hipEventCreate(&e0), "event");
        ck(hipEventCreate(&e1), "event");
        const bool can = gdn_rec_chunked(state, in.h, in.gate, in.beta, oc, in.T, 0) == hipSuccess &&
                         hipDeviceSynchronize() == hipSuccess;
        if (!can) (void) hipGetLastError();
        std::vector<float> t[2];
        for (int i = 0; can && i < 5 + 21; ++i)
            for (int j = 0; j < 2; ++j) {
                const int v = (i + j) % 2;
                ck(hipMemcpy(state, in.state0, st * 4, hipMemcpyDeviceToDevice), "state");
                ck(hipEventRecord(e0), "event e0");
                if (v == 0) gdn_rec_kh_kernel<<<HK * NCB, dim3(CB, RG)>>>(state, in.h, in.gate, in.beta, oc, in.T);
                else ck(gdn_rec_chunked(state, in.h, in.gate, in.beta, oc, in.T, 0), "chunked");
                ck(hipEventRecord(e1), "event e1");
                ck(hipEventSynchronize(e1), "timed");
                float ms = 0.0f;
                ck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
                if (i >= 5) t[v].push_back(ms);
            }
        if (can) {
            const float kh = median(t[0]), kc = median(t[1]);
            std::printf("    T = %-5lld %8.1f us -> %8.1f us  %.2fx\n", (long long) T, 1000.0f * kh, 1000.0f * kc, kh / kc);
        } else {
            std::printf("    chunked: not on this card\n");
        }
        hipEventDestroy(e0); hipEventDestroy(e1);
        hipFree(state); hipFree(oc);
        if (!can) return;
    }
}

// The two kernels at a given number of blocks per SM, as on cards with more or fewer SMs than this one: the kernel
// before puts ceil(192 / SMs) of its blocks on an SM, gdn_rec_kh_kernel ceil(64 / SMs), and the busiest SM sets the
// pace (every block walks the whole chunk).  b blocks per SM here: b rounds of one block per SM, each round one launch
// of SMs blocks (the first heads; split in launches of at most the engine's grid), every launch on its own stream with
// its own state and output, all started together, so the block scheduler puts one block of each round on every SM.
// The kernels are the ones above, unchanged.
void scale(int64_t T) {
    int dev = 0, per_sm[kRecCount] = {};
    ck(hipGetDevice(&dev), "device");
    const GdnDevCaps& caps = gdn_dev_caps(dev);
    const int sms = caps.sms;
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[kBefore], gdn_rec_cols_pipe_kernel, CB * RG, 0), "occupancy");
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[kKeyHead], gdn_rec_kh_kernel, CB * RG, 0), "occupancy");
    constexpr int kMaxB = 6, kMaxLaunches = 6;
    const int full[kRecCount] = {HV * NCB, HK * NCB};   // the grids as the engine launches them
    auto parts = [&](int v) { return (sms + full[v] - 1) / full[v]; };   // launches per round
    Inputs in(T, 0xC7);
    const size_t st = (size_t) S * HV * S, oc_n = (size_t) T * HV * S;
    float* state[kMaxLaunches];
    float* oc[kMaxLaunches];
    hipStream_t stream[kMaxLaunches];
    hipEvent_t e0, e1, done[kMaxLaunches];
    ck(hipEventCreate(&e0), "event");
    ck(hipEventCreate(&e1), "event");
    for (int c = 0; c < kMaxLaunches; ++c) {
        state[c] = dalloc<float>(st);
        oc[c] = dalloc<float>(oc_n);
        ck(hipStreamCreateWithFlags(&stream[c], hipStreamNonBlocking), "stream");
        ck(hipEventCreateWithFlags(&done[c], hipEventDisableTiming), "event");
    }
    struct Case { int v, b; };
    std::vector<Case> cases;
    for (int v = 0; v < kRecCount; ++v)
        for (int b = 1; b <= std::min(kMaxB, per_sm[v]); ++b)
            if (b * parts(v) <= kMaxLaunches) cases.push_back({v, b});
    auto run = [&](const Case& cs) {
        for (int c = 0; c < kMaxLaunches; ++c) ck(hipMemcpy(state[c], in.state0, st * 4, hipMemcpyDeviceToDevice), "state");
        ck(hipDeviceSynchronize(), "sync");
        const int np = parts(cs.v), n = cs.b * np;
        ck(hipEventRecord(e0, stream[0]), "event e0");
        for (int c = 0; c < n; ++c) {
            const int k = c % np, grid = sms / np + (k < sms % np ? 1 : 0);   // round c / np, part k
            if (c > 0) ck(hipStreamWaitEvent(stream[c], e0, 0), "wait e0");
            if (cs.v == kBefore)
                gdn_rec_cols_pipe_kernel<<<grid, dim3(CB, RG), 0, stream[c]>>>(state[c], in.h, in.gate, in.beta, oc[c], T);
            else
                gdn_rec_kh_kernel<<<grid, dim3(CB, RG), 0, stream[c]>>>(state[c], in.h, in.gate, in.beta, oc[c], T);
            ck(hipEventRecord(done[c], stream[c]), "event done");
        }
        for (int c = 1; c < n; ++c) ck(hipStreamWaitEvent(stream[0], done[c], 0), "wait done");
        ck(hipEventRecord(e1, stream[0]), "event e1");
        ck(hipEventSynchronize(e1), "scale");
        float ms = 0.0f;
        ck(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        return ms;
    };
    const int warm = 2, rounds = 9;
    std::vector<std::vector<float>> t(cases.size());
    for (int i = 0; i < warm + rounds; ++i)
        for (size_t j = 0; j < cases.size(); ++j) {
            const size_t k = (i + j) % cases.size();   // a different case first in each round
            const float ms = run(cases[k]);
            if (i >= warm) t[k].push_back(ms);
        }
    auto us = [&](int v, int b) {   // per token, or < 0 if not measured
        for (size_t k = 0; k < cases.size(); ++k)
            if (cases[k].v == v && cases[k].b == b) return 1000.0f * median(t[k]) / (float) T;
        return -1.0f;
    };
    std::printf("  per token at a given number of blocks per SM (%lld tokens, medians of %d alternating runs; this card has "
                "%d SMs):\n", (long long) T, rounds, sms);
    std::printf("    blocks per SM   before      gdn_rec_kh_kernel\n");
    for (int b = 1; b <= kMaxB; ++b) {
        const float u0 = us(kBefore, b), u1 = us(kKeyHead, b);
        if (u0 < 0 && u1 < 0) continue;
        char a0[32] = "-", a1[32] = "-";
        if (u0 >= 0) std::snprintf(a0, sizeof a0, "%.3f us", u0);
        if (u1 >= 0) std::snprintf(a1, sizeof a1, "%.3f us", u1);
        std::printf("    %8d        %-11s %s\n", b, a0, a1);
    }
    std::printf("  so on a card with N SMs (the kernel before puts ceil(192 / N) blocks on an SM, gdn_rec_kh_kernel "
                "ceil(64 / N), at most %d):\n", per_sm[kKeyHead]);
    const int bands[][2] = {{192, 0}, {96, 191}, {64, 95}, {48, 63}, {39, 47}, {32, 38}};
    for (const auto& bd : bands) {
        const int nsm = bd[0], b0 = (192 + nsm - 1) / nsm, b1 = (64 + nsm - 1) / nsm;
        const float u0 = us(kBefore, b0), u1 = us(kKeyHead, b1);
        char range[32];
        if (bd[1]) std::snprintf(range, sizeof range, "%d-%d SMs", bd[0], bd[1]);
        else std::snprintf(range, sizeof range, "%d+ SMs", bd[0]);
        if (u0 < 0 || u1 < 0)
            std::printf("    %-12s before %d / new %d per SM: not measured on this card\n", range, b0, b1);
        else
            std::printf("    %-12s before %d / new %d per SM: %.3f -> %.3f us per token, %.2fx\n", range, b0, b1, u0, u1,
                        u0 / u1);
    }
    for (int c = 0; c < kMaxLaunches; ++c) {
        hipFree(state[c]);
        hipFree(oc[c]);
        hipStreamDestroy(stream[c]);
        hipEventDestroy(done[c]);
    }
    hipEventDestroy(e0);
    hipEventDestroy(e1);
}

// The engine's grids on N of this card's SMs.  scale() puts as many blocks on every SM as the busiest SM of a card with
// N SMs gets; on that card only some SMs get that many (192 blocks on 80 SMs: 3 on 32 SMs, 2 on the other 48), the
// rest of the card has less to do, and the estimate came out 4-9 % above the real launch on two cards.  Here the
// recurrences run as the engine launches them, while hold_sm keeps all but N SMs: its blocks go out first, a small
// kernel on the timed launch's stream waits until they all sit, and one after the timed launch lets them go.  land()
// shows for every N where the two grids land: none on a held SM, and how many blocks share the busiest SM.  The
// recurrences are the ones above, unchanged; L2, memory and clock stay this card's.
void fewer_sms(int64_t T) {
    int dev = 0, hold_per_sm = 0, per_sm[kRecCount] = {};
    ck(hipGetDevice(&dev), "device");
    const GdnDevCaps& caps = gdn_dev_caps(dev);
    const int sms = caps.sms, optin = caps.optin_smem, smem_sm = caps.smem_per_sm, reserved = caps.reserved_smem;
    for (const void* f : {(const void*) hold_sm, (const void*) land}) {
        ck(hipFuncSetAttribute(f, hipFuncAttributeMaxDynamicSharedMemorySize, optin), "shared memory");
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        ck(cudaFuncSetAttribute(f, cudaFuncAttributePreferredSharedMemoryCarveout, (int) cudaSharedmemCarveoutMaxShared),
           "carveout");
#endif
    }
    // Loaded now rather than at a first launch: with lazy loading (CUDA 12's default) a kernel's first launch may wait
    // until the device is idle, and so for hold_sm, which waits for release_sms.
    hipFuncAttributes fa[kRecCount], fx;
    ck(hipFuncGetAttributes(&fa[kBefore], gdn_rec_cols_pipe_kernel), "attributes");
    ck(hipFuncGetAttributes(&fa[kKeyHead], gdn_rec_kh_kernel), "attributes");
    for (const void* f : {(const void*) hold_sm, (const void*) wait_sitting, (const void*) release_sms, (const void*) land})
        ck(hipFuncGetAttributes(&fx, f), "attributes");
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&hold_per_sm, hold_sm, 1, optin), "occupancy");
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[kBefore], gdn_rec_cols_pipe_kernel, CB * RG, 0), "occupancy");
    ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm[kKeyHead], gdn_rec_kh_kernel, CB * RG, 0), "occupancy");
    const int grid[kRecCount] = {HV * NCB, HK * NCB};   // as the engine launches them
    std::printf("  the engine's grids on N of this card's %d SMs (%lld tokens; the other SMs held by a sleeping kernel, see "
                "fewer_sms):\n", sms, (long long) T);
    const int left = smem_sm - optin - reserved;   // shared memory a holding block leaves on its SM
    if (hold_per_sm != 1 || (int) fa[kBefore].sharedSizeBytes + reserved <= left ||
        (int) fa[kKeyHead].sharedSizeBytes + reserved <= left) {
        std::printf("    not on this card: a block of a recurrence would fit beside a holding block (%d bytes left)\n",
                    left);
        return;
    }
    // land(): as much dynamic shared memory as still lets as many of its blocks share an SM as of the recurrence
    int land_smem[kRecCount];
    for (int v = 0; v < kRecCount; ++v) {
        int lo = 0, hi = optin;
        while (lo < hi) {
            const int mid = (lo + hi + 1) / 2;
            int nb = 0;
            ck(hipOccupancyMaxActiveBlocksPerMultiprocessor(&nb, land, CB * RG, mid), "occupancy");
            if (nb >= per_sm[v]) lo = mid;
            else hi = mid - 1;
        }
        land_smem[v] = lo;
    }
    // N: all SMs, and below that the SM counts of cards and the band edges, as long as both grids fit at once
    std::vector<int> ns = {sms};
    for (const int n : {170, 144, 132, 128, 112, 108, 96, 95, 84, 82, 80, 76, 72, 70, 66, 64, 63, 60, 56, 52, 48, 47, 46, 44,
                        40, 39, 38, 36, 34, 32})
        if (n < sms && (int64_t) n * per_sm[kBefore] >= grid[kBefore] && (int64_t) n * per_sm[kKeyHead] >= grid[kKeyHead])
            ns.push_back(n);

    Inputs in(T, 0xD5);
    const size_t st = (size_t) S * HV * S, oc_n = (size_t) T * HV * S;
    float* state = dalloc<float>(st);
    float* oc = dalloc<float>(oc_n);
    unsigned long long* sitting = dalloc<unsigned long long>(1);
    unsigned* flags = dalloc<unsigned>(4);
    unsigned *release = flags, *late = flags + 1, *landed = flags + 2, *apart = flags + 3;
    int* where = dalloc<int>((size_t) sms + grid[kBefore]);   // the holding blocks' SMs, then land()'s
    ck(hipMemset(sitting, 0, sizeof(*sitting)), "memset");
    ck(hipMemset(flags, 0, 4 * sizeof(unsigned)), "memset");
    hipStream_t s_hold, s_run;
    ck(hipStreamCreateWithFlags(&s_hold, hipStreamNonBlocking), "stream");
    ck(hipStreamCreateWithFlags(&s_run, hipStreamNonBlocking), "stream");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "event");
    ck(hipEventCreate(&e1), "event");
    unsigned long long all = 0;   // holding blocks launched so far: sitting counts every one that sat down
    unsigned gen = 0;
    auto hold = [&](int n) {   // all but n SMs, before the next launch on s_run
        if (n >= sms) return;
        ++gen;
        all += (unsigned long long) (sms - n);
        hold_sm<<<sms - n, 1, optin, s_hold>>>(sitting, release, gen, where, late);
        ck(hipGetLastError(), "hold_sm");
        const hipError_t q = hipStreamQuery(s_hold);   // hands the launch to the GPU now (Windows collects launches)
        if (q != hipErrorNotReady) ck(q, "hold_sm");
        (void) hipGetLastError();   // not ready is no error
        wait_sitting<<<1, 1, 0, s_run>>>(sitting, all, late);
    };
    auto let_go = [&](int n) {
        if (n < sms) release_sms<<<1, 1, 0, s_run>>>(release, gen);
    };
    auto settle = [&](const char* what) {
        ck(hipStreamSynchronize(s_run), what);
        ck(hipStreamSynchronize(s_hold), what);
    };
    auto count = [&](const unsigned* c) {   // after settle()
        unsigned h = 0;
        ck(hipMemcpy(&h, c, sizeof(h), hipMemcpyDeviceToHost), "count");
        return h;
    };
    auto done = [&] {
        hipEventDestroy(e0);
        hipEventDestroy(e1);
        hipStreamDestroy(s_hold);
        hipStreamDestroy(s_run);
        hipFree(state); hipFree(oc); hipFree(sitting); hipFree(flags); hipFree(where);
    };

    // where the grids land, once per N
    struct Landing { bool held = true; int busiest[kRecCount] = {}, on[kRecCount] = {}; };
    std::vector<Landing> lands(ns.size());
    for (size_t i = 0; i < ns.size(); ++i) {
        const int n = ns[i];
        for (int v = 0; v < kRecCount; ++v) {
            bool sat = false;
            unsigned apart0 = 0;
            for (int attempt = 0; attempt < 2 && !sat; ++attempt) {
                const unsigned late0 = count(late);
                apart0 = count(apart);
                ck(hipMemsetAsync(landed, 0, sizeof(unsigned), s_run), "memset");
                hold(n);
                land<<<grid[v], dim3(CB, RG), land_smem[v], s_run>>>(where + sms, landed, apart);
                ck(hipGetLastError(), "land");
                let_go(n);
                settle("land");
                sat = count(late) == late0;
            }
            if (!sat) {   // twice: the holding kernel and the launches beside it do not run at the same time here
                std::printf("    not on this card: the other SMs could not be held (the kernel holding them and the "
                            "launches beside it did not run at the same time)\n");
                done();
                return;
            }
            std::vector<int> w((size_t) sms + grid[v]);
            ck(hipMemcpy(w.data(), where, w.size() * sizeof(int), hipMemcpyDeviceToHost), "where");
            std::map<int, int> held, blocks;
            for (int b = 0; b < (n < sms ? sms - n : 0); ++b) ++held[w[b]];
            for (int b = 0; b < grid[v]; ++b) ++blocks[w[sms + b]];
            bool ok = count(apart) == apart0 && (int) held.size() == (n < sms ? sms - n : 0) && (int) blocks.size() <= n;
            int most = 0, on = 0;
            for (const auto& sb : blocks) {
                if (held.count(sb.first)) ok = false;
                if (sb.second > most) { most = sb.second; on = 0; }
                if (sb.second == most) ++on;
            }
            lands[i].held = lands[i].held && ok;
            lands[i].busiest[v] = most;
            lands[i].on[v] = on;
        }
    }

    // the timings: every N and recurrence once per round, a different one first in each round
    struct Case { size_t i; Rec v; };
    std::vector<Case> cases;
    for (size_t i = 0; i < ns.size(); ++i)
        if (lands[i].held)
            for (int v = 0; v < kRecCount; ++v) cases.push_back({i, (Rec) v});
    auto run = [&](const Case& cs) {   // ms, or < 0 if the SMs were not held for the whole launch
        const int n = ns[cs.i];
        const unsigned late0 = count(late);
        ck(hipMemcpyAsync(state, in.state0, st * 4, hipMemcpyDeviceToDevice, s_run), "state");
        hold(n);
        ck(hipEventRecord(e0, s_run), "event");
        run_rec(cs.v, state, in, oc, s_run);
        ck(hipEventRecord(e1, s_run), "event");
        let_go(n);
        settle("fewer SMs");
        if (count(late) != late0) return -1.0f;
        float ms = 0.0f;
        ck(hipEventElapsedTime(&ms, e0, e1), "event");
        return ms;
    };
    const int warm = 2, rounds = 15, max_dropped = 5;
    std::vector<std::vector<float>> t(cases.size());
    int dropped = 0;
    for (int r = 0; r < warm + rounds && dropped <= max_dropped; ++r)
        for (size_t j = 0; j < cases.size() && dropped <= max_dropped; ++j) {
            const size_t k = (r + j) % cases.size();
            const float ms = run(cases[k]);
            if (ms < 0.0f) ++dropped;
            else if (r >= warm) t[k].push_back(ms);
        }
    if (dropped > max_dropped) {   // each such run waits for a limit of a second or so
        std::printf("    stopped: in %d runs the other SMs were not held for the whole launch\n", dropped);
        done();
        return;
    }
    auto us = [&](size_t i, int v) {   // per token, or < 0 if not measured
        for (size_t k = 0; k < cases.size(); ++k)
            if (cases[k].i == i && cases[k].v == v && !t[k].empty()) return 1000.0f * median(t[k]) / (float) T;
        return -1.0f;
    };
    auto blocks_on = [](char* out, size_t size, int most, int on) {
        std::snprintf(out, size, "%d block%s on %d SM%s", most, most == 1 ? "" : "s", on, on == 1 ? "" : "s");
    };
    std::printf("  (medians of %d alternating runs; L2, memory and clock stay this card's)\n", rounds);
    std::printf("      N   before: busiest SM   new: busiest SM      us per token, before -> new\n");
    for (size_t i = 0; i < ns.size(); ++i) {
        if (!lands[i].held) {
            std::printf("    %3d   the other SMs were not held (a block landed on one, or a wait ran out)\n", ns[i]);
            continue;
        }
        char b0[40], b1[40];
        blocks_on(b0, sizeof b0, lands[i].busiest[kBefore], lands[i].on[kBefore]);
        blocks_on(b1, sizeof b1, lands[i].busiest[kKeyHead], lands[i].on[kKeyHead]);
        const float u0 = us(i, kBefore), u1 = us(i, kKeyHead);
        if (u0 < 0.0f || u1 < 0.0f) std::printf("    %3d   %-20s %-20s not measured\n", ns[i], b0, b1);
        else std::printf("    %3d   %-20s %-20s %.3f -> %.3f   %.2fx\n", ns[i], b0, b1, u0, u1, u0 / u1);
    }
    if (dropped) std::printf("    (%d runs dropped: the other SMs were not held for the whole launch)\n", dropped);
    std::printf("  so on a card with N SMs, as measured here (the kernel before puts ceil(192 / N) blocks on the busiest SM, "
                "gdn_rec_kh_kernel ceil(64 / N)):\n");
    const int bands[][2] = {{96, 191}, {64, 95}, {48, 63}, {39, 47}, {32, 38}};
    for (const auto& bd : bands) {
        const int b0 = (192 + bd[0] - 1) / bd[0], b1 = (64 + bd[0] - 1) / bd[0];
        float lo = 0.0f, hi = 0.0f;
        int cnt = 0, nmin = 0, nmax = 0;
        for (size_t i = 0; i < ns.size(); ++i) {
            const float u0 = us(i, kBefore), u1 = us(i, kKeyHead);
            if (ns[i] < bd[0] || ns[i] > bd[1] || u0 < 0.0f || u1 < 0.0f) continue;
            const float x = u0 / u1;
            if (cnt == 0 || x < lo) lo = x;
            if (cnt == 0 || x > hi) hi = x;
            if (cnt == 0 || ns[i] < nmin) nmin = ns[i];
            if (cnt == 0 || ns[i] > nmax) nmax = ns[i];
            ++cnt;
        }
        char range[32];
        std::snprintf(range, sizeof range, "%d-%d SMs", bd[0], bd[1]);
        if (cnt > 0)
            std::printf("    %-12s before %d / new %d per SM: %.2fx to %.2fx (%d to %d SMs)\n", range, b0, b1, lo, hi, nmin,
                        nmax);
        else if (bd[0] > sms)
            std::printf("    %-12s before %d / new %d per SM: more SMs than this card has (see the estimate above)\n", range,
                        b0, b1);
        else
            std::printf("    %-12s before %d / new %d per SM: not measured\n", range, b0, b1);
    }
    done();
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false, do_self = false, do_long = false, do_bench_tc = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        if (std::strcmp(argv[i], "--selftest-frag") == 0) do_self = true;
        if (std::strcmp(argv[i], "--long") == 0) do_long = true;
        if (std::strcmp(argv[i], "--bench-tc") == 0) do_bench_tc = true;
    }
    const GdnDevCaps& caps = gdn_dev_caps(0);
    if (!caps.valid) ck(hipErrorNoDevice, "device");
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    std::printf("gdn_rec_parity on %s (gfx%d%d, %d CUs)\n", caps.name, caps.major, caps.minor, caps.sms);
#else
    std::printf("gdn_rec_parity on %s (sm_%d%d)\n", caps.name, caps.major, caps.minor);
#endif
    int fails = 0;
    if (do_self) {   // the tensor-core helpers alone (one warp each, any sm_80+ card; the device code below sm_80 traps)
#if defined(__HIPCC__)
        std::printf("--selftest-frag: CUDA tensor-core helpers are not built under HIP (skipped)\n");
        return 77;
#else
        if (caps.major < 8) { std::printf("--selftest-frag: the tensor-core helpers need sm_80 or newer (skipped)\n"); return 77; }
        fails = selftest_frag();
        std::printf("gdn_rec_parity: %d failures\n", fails);
        return fails ? 1 : 0;
#endif
    }
    if (do_bench_tc) {   // the tensor-core timings alone
        for (const int64_t T : {(int64_t) 2048, (int64_t) 8192, (int64_t) 32768}) bench(T, true);
        return 0;
    }
    const int64_t Ts[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 33, 257, 1000, 4099};
    uint64_t seed = 11;
    for (const int64_t T : Ts) fails += check_bits(T, seed++);
    for (const int64_t T : Ts) fails += check_chunked(T, seed++);
    for (const int64_t T : {(int64_t) 8192, (int64_t) 32768}) fails += check_chunked(T, seed++);
    for (const int64_t T : Ts) fails += check_tc(T, seed++);
    for (const int64_t T : {(int64_t) 8192, (int64_t) 32768}) fails += check_tc(T, seed++);
    for (const int64_t T : {(int64_t) 4099, (int64_t) 32768}) { fails += check_tc_stress(T, seed); seed += 8; }
    if (do_long) fails += check_tc(51820, seed++);   // the engine's longest prompt (about 7 GB of inputs and outputs)
    if (do_bench) {
        std::printf("--bench: the prompt path's DeltaNet recurrence\n");
        bench(2048);
        bench(8192);
        bench(32768);
        chunked_sweep();
        scale(8192);
        fewer_sms(8192);
    }
    std::printf("gdn_rec_parity: %d failures\n", fails);
    return fails ? 1 : 0;
}
