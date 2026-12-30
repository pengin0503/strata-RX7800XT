// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{quantize.cu,vecdotq.cuh,mmvq.cu,common.cuh}
// and ggml/src/ggml-common.h. See docs/native-mmvq.md for exact scope.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Direct __builtin_amdgcn_sudot4 + fmaf + tuned __launch_bounds__(128, 4) in q8_wave32_kernel.
//   - Preserves all public signatures and dynamic env toggles (STRATA_Q8_WAVE, STRATA_DENSE_I8_TC_MIN_T, etc.).

#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/q6_head_reduce.hpp"
#include "strata/kernels/swift_q6_pack.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "mmvq_env.hpp"
#include "../mmvq_fused_plan.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mtp_q4_packed.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "s26_tsum.cuh"
#if !defined(STRATA_HIP_GFX906)
#include "q8_1_il.cuh"
#endif
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <unordered_map>
#include <cstdio>
#include <vector>

#include "native_qsa_gate.cuh"

#if defined(__HIP_PLATFORM_AMD__)
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

// Wave s11p77: RDNA3 MMVQ/MMQ dispatch threshold invariants.
static_assert(::strata::gfx1101::ext_wave5::rdna3_mmvq_mmid_max_batch(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::Q4_K) == 4);
static_assert(::strata::gfx1101::ext_wave5::rdna3_mmvq_mmid_max_batch(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::IQ4_XS) == 6);
static_assert(::strata::gfx1101::ext_wave5::rdna3_mmvq_mmid_max_batch(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::Q8_0) == 8);
static_assert(::strata::gfx1101::ext_wave5::rdna3_0_mmvq_ncols1_rows(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::Q4_K) == 1);
static_assert(::strata::gfx1101::ext_wave5::rdna3_0_mmvq_ncols1_rows(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::Q6_K) == 2);
static_assert(::strata::gfx1101::ext_wave5::rdna3_0_mmvq_ncols1_rows(
                  ::strata::gfx1101::ext_wave5::GgmlQuantTag::Q8_0) == 8);

#if defined(__gfx1101__)
#include "../hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"
#include "../hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
#endif
#endif

namespace strata::kernels {

bool rdna_q6k_enabled();
bool rdna_q6k_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_kq_mmvq(int type, const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);
bool rdna_q80_wmma_mmvq(const void* w, const void* xq, float* y, int n_in, int n_out, int ncols, void* stream);

namespace {
int mmvq_parse_env_int(const char* v, int default_val) {
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    return static_cast<int>(parsed);
}

#if defined(__HIP_PLATFORM_AMD__)
constexpr bool w5_quant_tag(int ggml_type, ::strata::gfx1101::ext_wave5::GgmlQuantTag& out) noexcept {
    using T = ::strata::gfx1101::ext_wave5::GgmlQuantTag;
    switch (ggml_type) {
    case 2:  out = T::Q4_0;    return true;
    case 6:  out = T::Q5_0;    return true;
    case 7:  out = T::Q5_1;    return true;
    case 8:  out = T::Q8_0;    return true;
    case 12: out = T::Q4_K;    return true;
    case 13: out = T::Q5_K;    return true;
    case 14: out = T::Q6_K;    return true;
    case 16: out = T::IQ2_XXS; return true;
    case 17: out = T::IQ2_XS;  return true;
    case 18: out = T::IQ3_XXS; return true;
    case 20: out = T::IQ4_NL;  return true;
    case 21: out = T::IQ3_S;   return true;
    case 22: out = T::IQ2_S;   return true;
    case 23: out = T::IQ4_XS;  return true;
    default: return false;
    }
}

inline int w5_mmvq_max_batch(int ggml_type, int fallback) noexcept {
    ::strata::gfx1101::ext_wave5::GgmlQuantTag tag{};
    if (!w5_quant_tag(ggml_type, tag)) return fallback;
    const int cap = ::strata::gfx1101::ext_wave5::rdna3_mmvq_mmid_max_batch(tag);
    return (cap > 0 && cap < fallback) ? cap : fallback;
}

inline int w5_ncols1_rows(int ggml_type, int fallback) noexcept {
    ::strata::gfx1101::ext_wave5::GgmlQuantTag tag{};
    if (!w5_quant_tag(ggml_type, tag)) return fallback;
    return ::strata::gfx1101::ext_wave5::rdna3_0_mmvq_ncols1_rows(tag);
}

inline bool w5_prefer_mmq(int ggml_type, int ncols) noexcept {
    ::strata::gfx1101::ext_wave5::GgmlQuantTag tag{};
    if (!w5_quant_tag(ggml_type, tag)) return true;
    return ::strata::gfx1101::ext_wave5::rdna3_0_prefer_mmq(tag, ncols);
}
#else
inline int w5_mmvq_max_batch(int /*ggml_type*/, int fallback) noexcept { return fallback; }
inline int w5_ncols1_rows(int /*ggml_type*/, int fallback) noexcept { return fallback; }
inline bool w5_prefer_mmq(int /*ggml_type*/, int /*ncols*/) noexcept { return true; }
#endif
}  // namespace

#include "native_mmvq_quant_single.cuh"
#include "native_mmvq_multi.cuh"
#include "native_mmvq_il_kernels.cuh"
#include "native_mmvq_packed.cuh"

namespace {

void validate_mmvq_args(int n_in, int n_out, int ncols, int block_elems,
                        const void* weights, const void* x_q8_1, float* y, void* stream) {
    validate_shape(n_in, ncols, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
}

template <int BlockElems, void (*MmvqFn)(const void*, const void*, float*, int, int, int, void*)>
void dispatch_large_f32(const void* weights, const float* x, void* scratch_q8_1,
                        float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, BlockElems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    MmvqFn(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

template <typename Traits, typename SingleLaunchFn>
void dispatch_large_tail(const void* weights, const void* x_q8_1, float* y,
                         int n_in, int n_out, int ncols, void* stream, SingleLaunchFn&& launch_single) {
    if (ncols > 1) {
        const int max_batch = (dev_class() == 4) ? w5_mmvq_max_batch(Traits::TYPE, MAX_NCOLS) : MAX_NCOLS;
        if (ncols > max_batch) {
            const std::size_t x_col_bytes = std::size_t(n_in / Q8K) * sizeof(Q81Block);
            const auto* xb = static_cast<const uint8_t*>(x_q8_1);
            for (int c0 = 0; c0 < ncols; c0 += max_batch) {
                const int nc = (ncols - c0 < max_batch) ? (ncols - c0) : max_batch;
                if (nc == 1) {
                    launch_single(reinterpret_cast<const Q81Block*>(xb + std::size_t(c0) * x_col_bytes),
                                  static_cast<cudaStream_t>(stream), dim3(WARP, WARPS));
                } else {
                    launch_multi<Traits>(weights, xb + std::size_t(c0) * x_col_bytes,
                                         y + std::size_t(c0) * std::size_t(n_out), n_in, n_out, nc, stream);
                }
            }
            launch_check();
            return;
        }
        launch_multi<Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    launch_single(static_cast<const Q81Block*>(x_q8_1), static_cast<cudaStream_t>(stream), dim3(WARP, WARPS));
    launch_check();
}

}  // namespace

void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }
void native_mmvq_set_b6_rows(int mode) { g_b6_rows = mode; }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    if (n_in > std::numeric_limits<int>::max() / ncols)
        throw std::invalid_argument("native_quantize_q8_1: n_in * ncols overflows int");
    const int n_total = n_in * ncols;
    if (dev_class() == 4 && (reinterpret_cast<std::uintptr_t>(x) & 15u) == 0u &&
        mmvq_env_flag("STRATA_Q81_VEC4", true)) {
        const int n_blocks = n_total / Q8K;
        const unsigned blocks = unsigned((std::size_t(n_blocks) * 8 + QUANT_THREADS - 1) / QUANT_THREADS);
        launch_pdl(native_quantize_q8_1_vec4_kernel, dim3(blocks), dim3(QUANT_THREADS), 0,
                   static_cast<cudaStream_t>(stream), x, static_cast<Q81Block*>(x_q8_1), n_blocks);
    } else {
        const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
        launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<cudaStream_t>(stream), x,
                   static_cast<Q81Block*>(x_q8_1), n_total);
    }
    launch_check();
}

bool try_qsa_gate_q8_1(const float* attn, const float* q_full, const float* staging, void* packed,
                       int heads, int head_dim, int rows, void* stream) {
    if ((head_dim != 128 && head_dim != 256) || rows < 1 || rows > MAX_NCOLS || heads < 1 ||
        heads > std::numeric_limits<int>::max() / head_dim / rows ||
        !attn || !q_full || !staging || !packed || !stream ||
        ((reinterpret_cast<std::uintptr_t>(attn) | reinterpret_cast<std::uintptr_t>(q_full) |
          reinterpret_cast<std::uintptr_t>(staging)) & 15u) || (reinterpret_cast<std::uintptr_t>(packed) & 3u) ||
        dev_class() != 4 || !mmvq_env_flag("STRATA_Q81_VEC4", true) ||
        !mmvq_env_flag("STRATA_QSA_GATE_Q8", true)) return false;
    const int count = heads * rows * (head_dim / Q8K);
    // A single 24-head row otherwise exposes just 3 or 6 workgroups.
    // Each wave packs four independent Q8_1 blocks without shared memory.
    auto* out = static_cast<Q81Block*>(packed);
    auto cs = static_cast<cudaStream_t>(stream);
    auto launch = [&]<int threads>() {
        const unsigned blocks = (unsigned(count) * 8 + threads - 1) / threads;
        if (head_dim == 128)
            qsa_gate_vec4_kernel<128, threads><<<blocks, threads, 0, cs>>>(attn, q_full, out, count);
        else
            qsa_gate_vec4_kernel<256, threads><<<blocks, threads, 0, cs>>>(attn, q_full, out, count);
    };
    if (mmvq_env_flag("STRATA_QSA_GATE_WAVE32", false))
        launch.operator()<32>();
    else
        launch.operator()<QUANT_THREADS>();
    launch_check();
    return true;
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    if (n_in > std::numeric_limits<int>::max() / ncols)
        throw std::invalid_argument("native_swiglu_quantize_q8_1: n_in * ncols overflows int");
    const int n_total = n_in * ncols;
    if (dev_class() == 4 && (reinterpret_cast<std::uintptr_t>(gate) & 15u) == 0u &&
        (reinterpret_cast<std::uintptr_t>(up) & 15u) == 0u && mmvq_env_flag("STRATA_Q81_VEC4", true)) {
        const int n_blocks = n_total / Q8K;
        const unsigned blocks = unsigned((std::size_t(n_blocks) * 8 + QUANT_THREADS - 1) / QUANT_THREADS);
        native_swiglu_quantize_q8_1_vec4_kernel<<<blocks, QUANT_THREADS, 0, static_cast<cudaStream_t>(stream)>>>(
            gate, up, static_cast<Q81Block*>(x_q8_1), n_blocks);
    } else {
        const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
        native_swiglu_quantize_q8_1_kernel<<<blocks, QUANT_THREADS, 0,
                                             static_cast<cudaStream_t>(stream)>>>(
            gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    }
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_mmvq_args(n_in, n_out, ncols, QK, weights, x_q8_1, y, stream);
    if (rdna_kq_mmvq(13, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    dispatch_large_tail<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream,
        [&](const Q81Block* x, cudaStream_t s, dim3 threads) {
            const auto* w = static_cast<const Q5KBlock*>(weights);
            const bool small_k = (dev_class() == 4)
                                     ? (w5_ncols1_rows(13, 1) > 1 && n_in / QK < VDR * WARPS * WARP / QI)
                                     : (n_in / QK < VDR * WARPS * WARP / QI);
            if (small_k)
                native_q5_k_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        });
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    dispatch_large_f32<QK, native_q5_k_mmvq>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

#if !defined(__HIPCC__)
namespace {
// Turing: Q2_0 one to four columns with one warp per RPW rows.  The exact layout gives each row four warps, a chunk of
// a 64-weight block per thread and a cross-warp reduction; at the engine's 2560 inputs (40 blocks a row) 48 of the 128
// threads have no chunk and the reduction is most of the time (QSA attn_q 2560x12288 at 3 columns: 80 us, 110 GB/s on
// an RTX 2080 Ti).  Here lane l runs the chunks of the exact kernel's threads l, 32+l, 64+l and 96+l in their loop
// order, adds the four sums as warp 0 adds the other warps' partials, then the same warp_sum: every output is bit for
// bit native_q2_0_mmvq_kernel's (one column) and launch_multi's exact layout (two to four).  80 -> 31 us at three
// columns, 37 -> 25 us at one.  STRATA_Q2_WARP=0 keeps the old kernels; =1 takes this one on any CUDA card.
constexpr int kQ20WarpRows = 4;
template <int NCOLS>
__global__ void __launch_bounds__(WARPS * WARP) q2_0_warp_rows_kernel(const Q20Block* __restrict__ w,
                                                                      const Q81Block* __restrict__ x,
                                                                      float* __restrict__ y, int n_in, int n_out) {
    using F = Q20Traits;
    constexpr int RPW = kQ20WarpRows;
    static_assert(F::T == 2 && F::BPI == WARPS * WARP / 2, "the lanes play the exact layout's threads");
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row0 = (int(blockIdx.x) * WARPS + int(threadIdx.x) / WARP) * RPW;
    if (row0 >= n_out) return;
    const int bpr = n_in / F::DIV, x_stride = n_in / Q8K;
    float acc[NCOLS][RPW];
#pragma unroll
    for (int v = 0; v < WARPS; ++v) {   // the exact kernel's thread WARP * v + lane
        const int tid = WARP * v + lane;
        const int kqs = F::kqs(tid);
        float tmp[NCOLS][RPW] = {};
        for (int kbx = tid / F::T; kbx < bpr; kbx += F::BPI) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < RPW; ++i) {
                if (row0 + i < n_out) {
                    const F::W wv = F::load(w + std::size_t(row0 + i) * bpr + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < RPW; ++i) acc[j][i] = v == 0 ? tmp[j][i] : acc[j][i] + tmp[j][i];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const float sum = warp_sum(acc[j][i]);
            if (lane == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        }
}
bool q2_0_warp_rows_on() {
    static std::atomic<int> on[16]{};   // by device ordinal: 0 unknown, 1 yes, -1 no
    const int env = []() {
        const char* v_q2w = std::getenv("STRATA_Q2_WARP");
        return (v_q2w && v_q2w[0] != '\0') ? (mmvq_env_disabled(v_q2w) ? 0 : (mmvq_env_enabled(v_q2w) ? 1 : 0)) : -1;
    }();
    if (env >= 0) return env == 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int st = on[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        st = ok && strata::sm75_default(maj, mnr) ? 1 : -1;   // Turing only, with STRATA_SM75_PERF=1
        on[dev].store(st, std::memory_order_release);
    }
    return st > 0;
}
}  // namespace
#endif

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_mmvq_args(n_in, n_out, ncols, 64, weights, x_q8_1, y, stream);
#if !defined(__HIPCC__)
    // one column always (bitwise the single-column kernel); two to four only where the exact layout is the one in use
    if (ncols <= 4 && (ncols == 1 || g_multi_exact) && q2_0_warp_rows_on()) {
        const auto* w = static_cast<const Q20Block*>(weights);
        const auto* x = static_cast<const Q81Block*>(x_q8_1);
        const auto s = static_cast<cudaStream_t>(stream);
        const int warps = (n_out + kQ20WarpRows - 1) / kQ20WarpRows;
        const unsigned blocks = unsigned((warps + WARPS - 1) / WARPS);
        switch (ncols) {
            case 1: q2_0_warp_rows_kernel<1><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 2: q2_0_warp_rows_kernel<2><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            case 3: q2_0_warp_rows_kernel<3><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
            default: q2_0_warp_rows_kernel<4><<<blocks, WARPS * WARP, 0, s>>>(w, x, y, n_in, n_out); break;
        }
        launch_check();
        return;
    }
#endif
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2)
        native_q2_0_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
    else
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    dispatch_large_f32<64, native_q2_0_mmvq>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_mmvq_args(n_in, n_out, ncols, 256, weights, x_q8_1, y, stream);
    dispatch_large_tail<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream,
        [&](const Q81Block* x, cudaStream_t s, dim3 threads) {
            const auto* w = static_cast<const Q3KBlock*>(weights);
            if (n_in / 256 < WARPS * WARP / 16)
                native_q3_k_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                native_q3_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        });
}

void native_q3_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    dispatch_large_f32<256, native_q3_k_mmvq>(weights, x, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_mmvq_args(n_in, n_out, ncols, 256, weights, x_q8_1, y, stream);
    if (rdna_kq_mmvq(23, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    dispatch_large_tail<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream,
        [&](const Q81Block* x, cudaStream_t s, dim3 threads) {
            const auto* w = static_cast<const IQ4XSBlock*>(weights);
            const bool small_k = (dev_class() == 4)
                                     ? (w5_ncols1_rows(23, 1) > 1 && n_in / 256 < 4 * WARPS * WARP / 32)
                                     : (n_in / 256 < 4 * WARPS * WARP / 32);
            if (small_k)
                native_iq4_xs_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        });
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_mmvq_args(n_in, n_out, ncols, 256, weights, x_q8_1, y, stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const bool w7_q4k_ok =
        strata::kernels::swift_w7_kq_gr_bridge::w7_kq_bridge_eligible(12, n_in, n_out, ncols);
    const uint32_t w8_11_q4k_mask = strata::swift_bridge::w8_to_w11_active_mask();
    const bool w8_mul24_on =
        (w8_11_q4k_mask & (1u << strata::swift_bridge::kW8Mul24KquantWmma)) != 0u;
    (void) w7_q4k_ok;
    (void) w8_mul24_on;
#endif
    if (rdna_kq_mmvq(12, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    dispatch_large_tail<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream,
        [&](const Q81Block* x, cudaStream_t s, dim3 threads) {
            const auto* w = static_cast<const Q4KBlock*>(weights);
            const bool small_k = (dev_class() == 4)
                                     ? (w5_ncols1_rows(12, 1) > 1 && n_in / 256 < WARPS * WARP / 16)
                                     : (n_in / 256 < WARPS * WARP / 16);
            if (small_k)
                native_q4_k_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                native_q4_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        });
}

void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    if (q6_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q6_PACKED=1 heads
    validate_mmvq_args(n_in, n_out, ncols, 256, weights, x_q8_1, y, stream);
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const bool w7_q6k_ok =
        strata::kernels::swift_w7_kq_gr_bridge::w7_kq_bridge_eligible(14, n_in, n_out, ncols);
    (void) w7_q6k_ok;
#endif
    if (rdna_q6k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    dispatch_large_tail<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream,
        [&](const Q81Block* x, cudaStream_t s, dim3 threads) {
            const auto* w = static_cast<const Q6KBlock*>(weights);
            if (n_in / 256 < WARPS * WARP / 32)
                native_q6_k_mmvq_kernel<true><<<unsigned((std::size_t(n_out) + WARPS - 1) / WARPS), threads, 0, s>>>(w, x, y, n_in, n_out);
            else
                native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
        });
}

#if defined(__HIPCC__)
#include "mtp_q4_packed.cuh"
#endif

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

template<int NCOLS>
void q8_0_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                      cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    const dim3 threads(WARP, WARPS);
    if (s26_tsum_on())
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
    else
        native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, true><<<unsigned(2 * n_out), threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
}

bool native_mmvq_pair(int ggml_type, const void* w1, const void* w2, const void* x_q8_1, float* y1, float* y2,
                      int n_in, int n_out, int ncols, void* stream) {
    using F = SmallTraits<Q80Block, 8>;
    // only where both calls would run native_mmvq_multi_kernel<F, ncols, WARPS, 1> (exact layout, not packed)
    const int pair_max_cols = (dev_class() == 4) ? w5_mmvq_max_batch(ggml_type, 8) : 8;
    if (ggml_type != 8 || !g_multi_exact || ncols < 2 || ncols > pair_max_cols || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 ||
        n_in / F::DIV < F::BPI || !w1 || !w2 || !x_q8_1 || !y1 || !y2 || !stream)
        return false;
    const auto& reg = q8_packed_registry();
    if (reg.count(w1) || reg.count(w2)) return false;
    const auto* a = static_cast<const Q80Block*>(w1);
    const auto* b = static_cast<const Q80Block*>(w2);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 2: q8_0_pair_launch<2>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 3: q8_0_pair_launch<3>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 4: q8_0_pair_launch<4>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 5: q8_0_pair_launch<5>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 6: q8_0_pair_launch<6>(a, b, x, y1, y2, n_in, n_out, s); break;
        case 7: q8_0_pair_launch<7>(a, b, x, y1, y2, n_in, n_out, s); break;
        default: q8_0_pair_launch<8>(a, b, x, y1, y2, n_in, n_out, s); break;
    }
    launch_check();
    return true;
}

// STRATA_Q8_WAVE=1 (opt-in, default OFF): dense Q8_0 GEMV of 1..4 columns as one Wave32 per R rows (RX 7800 XT gfx1101).
namespace {
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_Q8_WAVE32_BOUNDS __launch_bounds__(128, 4)
#else
#define STRATA_Q8_WAVE32_BOUNDS __launch_bounds__(128)
#endif
template <int BPR, int NC, int R>
__device__ __forceinline__ void q8_wave32_block(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_out, int row0) {
    constexpr int NIT = (BPR + 31) / 32;
    const int lane = int(threadIdx.x) & 31;
    if (row0 >= n_out) return;
    const int kqs = 2 * (lane & 3);
    int v[R][4][NIT][2];
    float d[R][4][NIT];
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
        for (int vw = 0; vw < 4; ++vw)
#pragma unroll
            for (int it = 0; it < NIT; ++it) {
                const int kbx = 8 * vw + (lane >> 2) + 32 * it;
                if (kbx < BPR && row0 + i < n_out) {
                    const Q80Block* b = w + std::size_t(row0 + i) * BPR + kbx;
                    const uint64_t v64 = load_u64_b2(b->qs, kqs);
                    v[i][vw][it][0] = static_cast<int>(static_cast<uint32_t>(v64));
                    v[i][vw][it][1] = static_cast<int>(static_cast<uint32_t>(v64 >> 32));
                    d[i][vw][it] = __half2float(b->d);
                }
            }
    float out[NC][R];
#pragma unroll
    for (int j = 0; j < NC; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float s = 0.0f;
#pragma unroll
            for (int vw = 0; vw < 4; ++vw) {
                float t = 0.0f;
#pragma unroll
                for (int it = 0; it < NIT; ++it) {
                    const int kbx = 8 * vw + (lane >> 2) + 32 * it;
                    if (kbx < BPR && row0 + i < n_out) {
                        const Q81Block* xb = x + std::size_t(j) * BPR + kbx;
                        const uint64_t u64 = load_u64_b2(xb->qs, kqs);
                        int sumi = mmvq_dp4a(v[i][vw][it][0], static_cast<int>(static_cast<uint32_t>(u64)), 0);
                        sumi = mmvq_dp4a(v[i][vw][it][1], static_cast<int>(static_cast<uint32_t>(u64 >> 32)), sumi);
                        const float d1 = __low2float(xb->ds);
                        t = fmaf(d[i][vw][it] * d1, float(sumi), t);
                    }
                }
                s = vw == 0 ? t : s + t;
            }
            out[j][i] = warp_sum(s);
        }
    if (lane == 0)
#pragma unroll
        for (int j = 0; j < NC; ++j)
#pragma unroll
            for (int i = 0; i < R; ++i)
                if (row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = out[j][i];
}
template <int BPR, int NC, int R>
STRATA_Q8_WAVE32_BOUNDS
__global__ void q8_wave32_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_out) {
    const int row0 = (int(blockIdx.x) * (int(blockDim.x) >> 5) + (int(threadIdx.x) >> 5)) * R;
    q8_wave32_block<BPR, NC, R>(w, x, y, n_out, row0);
}
template <int BPR, int R>
void q8_wave_launch(const Q80Block* w, const Q81Block* x, float* y, int n_out, int ncols, cudaStream_t s) {
    constexpr int NW = 4;
    const unsigned blocks = unsigned((n_out + NW * R - 1) / (NW * R));
    switch (ncols) {
        case 1: q8_wave32_kernel<BPR, 1, R><<<blocks, 32 * NW, 0, s>>>(w, x, y, n_out); break;
        case 2: q8_wave32_kernel<BPR, 2, R><<<blocks, 32 * NW, 0, s>>>(w, x, y, n_out); break;
        case 3: q8_wave32_kernel<BPR, 3, R><<<blocks, 32 * NW, 0, s>>>(w, x, y, n_out); break;
        default: q8_wave32_kernel<BPR, 4, R><<<blocks, 32 * NW, 0, s>>>(w, x, y, n_out); break;
    }
}
}  // namespace
bool q8_wave_on() {
    const bool default_on = (dev_class() == 4);
    const bool yes = mmvq_env_flag("STRATA_Q8_WAVE", default_on);
    if (yes) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata q8 wave: dense Q8_0 GEMVs of 1-4 columns as one wave32 per row (STRATA_Q8_WAVE=1, bitwise)\n");
    }
    return yes;
}
bool native_q8_0_wave_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    if (ncols < 1 || ncols > 4 || n_out <= 0 || n_in <= 0 || n_in % 32 != 0 || !weights || !x_q8_1 || !y || !stream ||
        (reinterpret_cast<std::uintptr_t>(y) & 3u) != 0u) return false;
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (n_in / 32) {
        case 16: q8_wave_launch<16, 2>(w, x, y, n_out, ncols, s); break;
        case 64: q8_wave_launch<64, 1>(w, x, y, n_out, ncols, s); break;
        case 80: q8_wave_launch<80, 1>(w, x, y, n_out, ncols, s); break;
        case 128: if (ncols == 1) q8_wave_launch<128, 1>(w, x, y, n_out, ncols, s); else q8_wave_launch<128, 2>(w, x, y, n_out, ncols, s); break;
        case 192: q8_wave_launch<192, 1>(w, x, y, n_out, ncols, s); break;
        default: return false;
    }
    launch_check();
    return true;
}
bool q8_wave_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    return q8_wave_on() && n_out <= 65536 && native_q8_0_wave_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    if (q8_packed_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_PACKED=1 tensors
    if (native_q8_0_is_inplace(weights)) {
        std::fprintf(stderr, "strata q8 inplace: packed kernel declined in-place tensor (%d x %d, ncols=%d)\n", n_out, n_in, ncols);
        std::abort();
    }
    if (q8_wave_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) return;   // STRATA_Q8_WAVE=1
    const int q80_wmma_min = (dev_class() == 4) ? w5_mmvq_max_batch(8, 8) : 8;
    if (ncols >= q80_wmma_min && rdna_q80_wmma_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); return; }
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

static int dense_i8_tc_min_t() {
    const int v = []() {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0' && !mmvq_env_disabled(e)) ? std::max(1, mmvq_parse_env_int(e, 9)) : 9;
    }();
    return v;
}

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
bool rdna_q6_head_reduce(const void*, const void*, float*, int32_t*, uint32_t*, void*, int);
#endif

bool try_q6_head_reduce(const void* w, const void* xq, float* scratch, int n_in, int n_out, int t,
                        int32_t* out, uint32_t* flags, void* stream) {
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
    // Do not skip either of the overrides ahead of rdna_q6k_mmvq in
    // native_mmvq. Fallback must happen before the first launch.
    if (!q6_head_reduce::shape_ok(n_in, n_out, t) || dense_i8_tc_min_t() <= 1 ||
        native_q6_k_packed_enabled() || q6_packed_registry().count(w) != 0) return false;
    const auto layout = q6_head_reduce::layout(std::getenv("STRATA_Q6_HEAD_REDUCE_LAYOUT"));
    if (!rdna_q6_head_reduce(w, xq, scratch, out, flags, stream, layout.mode)) return false;
    launch_check();
    static std::atomic<bool> announced[q6_head_reduce::num_layouts]{};
    auto& seen = announced[layout.mode];
    if (!seen.load(std::memory_order_relaxed) && !seen.exchange(true, std::memory_order_relaxed)) {
        if (layout.mode)
            std::fprintf(stderr, "strata Q6 head reduce: gfx1101 2048x248320 T=1 rows=%d layout=%d\n",
                         layout.rows_per_wave, layout.mode);
        else
            std::fprintf(stderr, "strata Q6 head reduce: gfx1101 2048x248320 T=1 rows=32\n");
    }
    return true;
#else
    (void) w; (void) xq; (void) scratch; (void) n_in; (void) n_out; (void) t;
    (void) out; (void) flags; (void) stream;
    return false;
#endif
}

#include "native_shared_q8_swiglu.cuh"
#include "native_mmvq_fused.cuh"

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    const bool gfx1101 = (dev_class() == 4);
    const bool prefer_mmq = !gfx1101 || w5_prefer_mmq(ggml_type, ncols);
    if (prefer_mmq && n_out >= 1024 && ncols >= dense_i8_tc_min_t() && ncols <= 16 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        !native_q8_0_is_inplace(weights) && !has_swift_q6_rows(weights, ggml_type)) {
        if (dense_i8_tc_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            strata::dispatch::kernel(strata::dispatch::kDense, 30, ggml_type, n_in, n_out, ncols);
            return;
        }
    }
    const bool rdna_wide_batch = gfx1101 && rdna_q6k_enabled() &&
        (ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 21 || ggml_type == 23);
    const int max_chunk = (gfx1101 && !rdna_wide_batch) ? w5_mmvq_max_batch(ggml_type, MAX_NCOLS) : MAX_NCOLS;
    if (ncols > max_chunk) {
        if (!x_q8_1 || !y || n_in <= 0 || n_in % Q8K != 0 || n_out <= 0)
            throw std::invalid_argument("native_mmvq: invalid dimensions or null buffer");
        const std::size_t col_blocks = std::size_t(n_in / Q8K);
        for (int j = 0; j < ncols; j += max_chunk) {
            const int nj = (ncols - j < max_chunk) ? (ncols - j) : max_chunk;
            native_mmvq(ggml_type, weights, static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * col_blocks,
                        y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, stream);
        }
        return;
    }
    strata::dispatch::kernel(strata::dispatch::kDense, 0, ggml_type, n_in, n_out, ncols);   // BW-MEASURE: the multi-column MMVQ kernels
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 21:
        if (rdna_kq_mmvq(21, weights, x_q8_1, y, n_in, n_out, ncols, stream)) { launch_check(); break; }
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}

#include "native_mmvq_il_tables.cuh"

} // namespace strata::kernels
