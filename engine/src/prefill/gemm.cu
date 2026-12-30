// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/w16_cache_reserve.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
#include "strata/kernels/native_mmvq.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif

#ifdef STRATA_USE_HIP
#include "wmma_gemm.h"
#endif
#include "prefill_env_config.hpp"

namespace strata::prefill {
int64_t Gemm::w16_device_reserve_by_device_[Gemm::kW16MaxDevices] = {};
void Gemm::set_w16_device_reserve_mib(int device, int64_t mib) {
    if (device < 0 || device >= kW16MaxDevices) return;
    w16_device_reserve_by_device_[device] = std::clamp<int64_t>(mib, 0, 1ll << 30);
}
int64_t Gemm::w16_device_reserve_mib(int device) {
    return (device >= 0 && device < kW16MaxDevices) ? w16_device_reserve_by_device_[device] : 0;
}
} // namespace strata::prefill
#if defined(STRATA_WMMA_GFX11)
#include "strata/prefill/shared_pfg.hpp"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp"
#include "swift_longctx_sdma_trim_w4_gfx1101.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__)
#include "strata/prefill/dense_fp4_tc.hpp"
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
#include "gemm_mxfp8.cuh"
#endif

#include <algorithm>
#include <atomic>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync
#endif

#include <cctype>
#include <cerrno>
#include <cstdint>
#include <initializer_list>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
#include "hipblaslt_tuning.hpp"
#include "strata/core/hipblaslt_workspace.hpp"
#include "swift_hipblaslt.hpp"
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <system_error>
#include <tuple>
#endif
#if defined(__HIPCC__) && defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <map>
#include <string>
#include <system_error>
#include <tuple>
#endif

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#endif

namespace strata::prefill {
#include "gemm_hiplt.inl"

#if !defined(__HIPCC__)
// ---- below sm_80: BF16 GEMMs without BF16 tensor cores (PR #655, #540, #395) ----------------------------------------
// Turing and Volta have no BF16 tensor cores: cublasGemmEx on CUDA_R_16BF inputs falls back to a SIMT fp32 kernel
// (magma_sgemmEx), a fifth of a 4K prompt on an RTX 2080 Ti (#655) and ~10% of a V100's prompt (#540).  BF16 -> FP16
// is exact for every value inside FP16's normal range (the 7-bit mantissa fits in 10 bits); weights and normalized
// activations sit there.  With the FP16 path, the weight is converted once per call and the activations in row
// slices, into the instance's own buffers, and the product runs as the FP16 GEMM (fp32 accumulate) on the tensor
// cores.  Finite values beyond FP16's range are clamped to +-65504 (#540) instead of becoming Inf.  A beta = 1
// product (STRATA_PREFILL_BF16X2's remainder, ~2^-9 of the original, deep in FP16's subnormal band) keeps cuBLAS.
//   Default: on for compute capability 7.0 - 7.4 (Volta: only the experimental STRATA_EXPERIMENTAL_SM60 build runs
//   there), OFF for 7.5 (RTX 20 in the ready-made engine: the sums round differently, so it is opt-in until it has
//   been gated).  STRATA_BF16_TC=1 / =0 turns it on / off on any 7.x card (=2, a test mode: on any card).
// Pascal (6.x) has no tensor cores and cuBLAS has no BF16 GEMM for it (#395, measured NOT_SUPPORTED on a P40): both
// operands are widened to fp32 by an exact shift and the product is cublasSgemm with the same fp32 accumulator.
namespace {
__global__ void __launch_bounds__(256) bf16_to_f16_kernel(const uint16_t* __restrict__ in, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float f = __uint_as_float((uint32_t) in[i] << 16);
        if (f > 65504.0f && !isinf(f)) f = 65504.0f;
        else if (f < -65504.0f && !isinf(f)) f = -65504.0f;
        out[i] = __float2half_rn(f);
    }
}
void bf16_to_f16(const uint16_t* in, uint16_t* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, reinterpret_cast<__half*>(out), n);
}
#if defined(STRATA_EXPERIMENTAL_SM60)   // Pascal runs only the experimental build
__global__ void __launch_bounds__(256) bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
void bf16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    bf16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
#endif
// The current device's compute capability as 10 * major + minor, per device (a layer split can mix cards); 0: not
// known, read as "not an old card" so a failed query keeps the cuBLAS BF16 call.
int current_cc() {
    static std::atomic<int> cc[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int v = cc[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        v = strata::cc_of(major, minor);
        cc[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
// 0: cuBLAS's BF16 GEMM, 1: through FP16 (tensor cores), 2: through FP32 (Pascal)
int bf16_path() {
    const int forced = []() {
        const char* v = std::getenv("STRATA_BF16_TC");
        return (v != nullptr && v[0] != '\0') ? parse_int_safe(v, 0) : -1;
    }();
    const int cc = current_cc();
    if (forced == 2 && cc > 0) return 1;   // a test mode: the FP16 path on any card (gemm_bf16_parity on sm_80+)
    if (cc <= 0 || cc >= 80) return 0;
    if (cc < 70) return 2;
    if (forced >= 0) return forced != 0 ? 1 : 0;
    return cc < 75 ? 1 : 0;
}
bool grow(uint16_t*& p, int64_t& have, int64_t want, cudaStream_t stream = nullptr) {   // `have`, `want`: 2-byte elements
    if (want <= 0) return want == 0;
    if ((uint64_t) want > SIZE_MAX / sizeof(uint16_t)) return false;
    if (have >= want) return true;
    if (p) {
        if (stream) (void) sync_stream_query_first(stream);
        (void) cudaFree(p);
    }
    p = nullptr;
    have = 0;
    if (cudaMalloc((void**) &p, (size_t) want * sizeof(uint16_t)) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have = want;
    return true;
}
constexpr int64_t kXSliceElems = 16ll << 20;   // 32 MiB of FP16 activations per slice (64 MiB as fp32)

#if defined(STRATA_EXPERIMENTAL_SM60)
// ---- Pascal, opt-in (STRATA_DENSE_F32=1): the dense projections' FP16-operand GEMMs as cublasSgemm ----------------
// Measured on a Tesla P40 (sm_61) with cuBLAS 12.4.5.8 (bench/results/2026-10-12-p40-sm61-kernels).  For FP16
// operands with FP32 sums cuBLAS has two Maxwell kernels there, maxwell_sgemm_fp16_64x64 and _32x128, and picks the
// slow one for most chunk sizes: the 10240 x 2560 qkv projection runs at 7.6 TFLOPS for T 7030-7040 and at 4.3 from
// T 7041 (49 -> 85 ms), and at 4.3-4.6 for two thirds of the T between 256 and 8192; the 12288-row query projection
// likewise.  A 7K-token prompt reads in 16.3 or 19.5 s by its token count.  cublasSgemm on FP32 copies
// (maxwell_sgemm_128x64) runs at 8.4-9.8 TFLOPS for every T from 512 (6.7+ from 256).  The copies are exact
// (FP16 -> FP32), and for the shapes and sizes taken here the two kernels add every output's products in the same
// order: the result is bitwise the cuBLAS FP16 call's (gemm_f32_parity: 5,201 chunk sizes on a P40 with cuBLAS 12.4, a
// measurement of this library, not a guarantee of cuBLAS's; below the sizes taken here - T under
// ~144 at 6144+ rows, under ~408 at 2560 rows - cuBLAS switches one of them to another kernel family and the bits
// differ, so those keep the FP16 call).  The weight goes through the BF16 path's conversion buffer (126 MiB for the
// largest, 21 MiB more than that path's own), the activations through its slices.
// Opt-in, and on Pascal (compute capability 6.x) only: the equality belongs to the cuBLAS build, so run
// gemm_f32_parity with yours before turning it on; newer cards have tensor cores for the FP16 call.
__global__ void __launch_bounds__(256) f16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(__ushort_as_half(in[i]));
}
void f16_to_f32(const uint16_t* in, float* out, int64_t n, cudaStream_t st) {
    if (n <= 0) return;
    f16_to_f32_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(in, out, n);
}
int g_dense_f32 = -1;   // gemm_set_dense_f32 (the parity test: 0 / 1 on any card); -1 = STRATA_DENSE_F32
bool dense_f32_on() {
    const bool env = []() {
        const char* v = std::getenv("STRATA_DENSE_F32");
        return v != nullptr && parse_int_safe(v, 0) != 0;
    }();
    if (g_dense_f32 >= 0) return g_dense_f32 != 0;
    if (!env) return false;
    const int cc = current_cc();
    return cc >= 60 && cc < 70;
}
// The smallest T taken for a weight of N rows and K columns (0: never): the measured shapes only - the 2560-column
// qkv (10240 rows), query (12288) and gate (6144) projections and the 2560-row output projections (6144 and 4096
// columns), each from a T where the FP32 route (its conversions included) is the faster one or within ~7% of the FP16
// call (the gate projection below ~1300 tokens, the 4096-column output projection near 4096) and well above the T
// where the two stop agreeing bitwise.  Every other shape (a row slice of a weight too) keeps the FP16 call.
int64_t dense_f32_min_t(int64_t N, int64_t K) {
    if (K == 2560 && (N == 10240 || N == 12288)) return 256;
    if (K == 2560 && N == 6144) return 512;
    if (N == 2560 && (K == 6144 || K == 4096)) return 4096;
    return 0;
}
#endif
}  // namespace
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
void gemm_set_dense_f32(int mode) { g_dense_f32 = mode; }
#else
void gemm_set_dense_f32(int) {}
#endif
bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || !X || !W || !Y || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    // The kernel copies hipBLASLt solution 1176 / 1177's summation order, which is only true of the library build the
    // table was calibrated with: take it only when the table makes hipBLASLt pick one of those two for this T.
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))   // (a short chunk may legitimately get another solution: not worth a line)
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it (a changed table or library; "
                                 "tools/hip/gfx1151-hipblaslt-100401.txt is the one measured)\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

#if defined(__HIPCC__)
// ---- RDNA2 (gfx103x): the prompt path's GEMMs as FP32 SGEMMs ------------------------------------------------------
// The GEMMs here take 16-bit inputs (FP16 or BF16) and write FP32 (rocBLAS's "HS" / "BS" types).  The rocBLAS the engine
// ships has tuned gfx1030 kernels for FP16 -> FP16 ("HH"), int8 and FP32 -> FP32 ("SS") only: every 16-bit-input,
// FP32-output GEMM runs a "fallback" kernel at ~5 TFLOPS.  Measured on an RX 6800 (ROCm 10.2.0a20260930) with the
// engine's exact calls (opA = T, opB = N, fp32 compute): at the Coder's prompt shapes the FP16 GEMMs of one fresh
// 12K-token prompt take 14.1 s, the same GEMMs as SGEMM on widened copies 4.7 s including the widening (e.g.
// N 10240 x T 8192 x K 2560: 86.7 -> 27.7 ms); the BF16 hyper-connection GEMMs 10.9 -> 7.5 ms (N 320, K 10240).
// Widening FP16 / BF16 to FP32 is exact and SGEMM accumulates in FP32 like the native call, so the products are the
// same up to summation order.  The weight is widened once per call, the activations in slices of up to 128 MiB of
// FP32 (an 8,192-token chunk at K = 2560 is one slice).  Small N (< 64: routers, gates) keeps the native call:
// there the widening costs more than the GEMM gains.  If the FP32 buffers cannot be allocated, the native call runs.
//   OPT-IN here: STRATA_RDNA2_SGEMM=1 turns it on for gfx103x devices (other cards keep the native call, also in a
//   mixed layer split); =all turns it on for every AMD card (A/B arms, tests); unset or 0 is the native path.  The
//   author ran it as the gfx103x default (RX 6800 343 -> 534 tok/s); it is not bit-identical to the native call.
namespace {
__global__ void __launch_bounds__(256, 4) rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void __launch_bounds__(256, 4) rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, cudaStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
// whether this GEMM runs as an SGEMM (see above)
bool rdna2_sgemm_on(int64_t N) {
    const int mode = []() {
        const char* v_env = std::getenv("STRATA_RDNA2_SGEMM");
        return (v_env == nullptr || v_env[0] == '\0') ? 0
             : (std::strcmp(v_env, "all") == 0 ? 2 : (parse_int_safe(v_env, 0) > 0 ? 1 : 0));
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        std::string arch_base;
        if (!cached_hip_dev_arch(dev, arch_base)) return false;
        v = std::strncmp(arch_base.c_str(), "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
// `have`, `want`: FP32 elements (the buffers are the instance's 2-byte tc_ buffers, sized in 2-byte elements)
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    if (want_f32 <= 0 || want_f32 > INT64_MAX / 2 || (uint64_t) want_f32 > SIZE_MAX / sizeof(float)) return false;
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) (void) cudaFree(p);
    p = nullptr;
    have_u16 = 0;
    if (cudaMalloc((void**) &p, (size_t) want_f32 * sizeof(float)) != cudaSuccess) { (void) cudaGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

// Y^T[N, T] (+)= W[N, K] . X^T[K, T] as SGEMMs on FP32 copies; false: not this card / shape, or no buffers (the caller
// runs its native GEMM, nothing was written)
bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y || !rdna2_sgemm_on(N)) return false;
    if (N > (INT64_MAX / 2) / K) return false;
    const int64_t nk = N * K;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    if (rows > (INT64_MAX / 2) / K) return false;
    const int64_t rk = rows * K;
    // growing frees a buffer an earlier GEMM on this stream may still read (as the sm_60 FP32 route does)
    if ((tc_w_ != nullptr && tc_w_elems_ < 2 * nk) || (tc_x_ != nullptr && tc_x_elems_ < 2 * rk)) {
        (void) sync_stream_query_first((hipStream_t) stream_);
    }
    if (!rdna2_grow(tc_w_, tc_w_elems_, nk) || !rdna2_grow(tc_x_, tc_x_elems_, rk)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (cudaStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (cudaStream_t) stream_);
        // every slice is a disjoint block of Y, so each gets the caller's beta
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}
#endif

bool Gemm::bf16_converts_x() const {
#if defined(__HIPCC__) || defined(STRATA_EXPERIMENTAL_SM60)
    return false;
#else
    return bf16_path() == 1;
#endif
}
#if !defined(__HIPCC__)
__global__ void __launch_bounds__(256) f16_to_bf16_kernel(const __half* __restrict__ in, uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uint16_t) (__float_as_uint(__half2float(in[i])) >> 16);   // exact: the value was a BF16
}
#endif
#if defined(__HIPCC__)
// RDNA3 Wave32 (gfx1101) fallback dot-product GEMM with 128-bit vectorized loads and pure DPP/permlanex16 reduction.
template <bool kBf16>
__global__ void __launch_bounds__(256, 2) hip_gemm_fallback_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                         float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                                         int64_t ldx, float beta) {
    for (int64_t n = blockIdx.x; n < N; n += gridDim.x) {
    const uint16_t* __restrict__ w_row = W + n * K;
    for (int64_t t = blockIdx.y; t < T; t += gridDim.y) {
    const uint16_t* __restrict__ x_row = X + t * ldx;
    float sum = 0.0f;
    if (((K & 7) == 0) && ((((uintptr_t) w_row | (uintptr_t) x_row) & 15u) == 0)) {
        const int64_t k8 = K >> 3;
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_row);
        auto acc_pair = [&](uint32_t wp, uint32_t xp) {
            if constexpr (kBf16) {
                sum = fmaf(__uint_as_float((wp & 0xffffu) << 16), __uint_as_float((xp & 0xffffu) << 16), sum);
                sum = fmaf(__uint_as_float(wp & 0xffff0000u), __uint_as_float(xp & 0xffff0000u), sum);
            } else {
                const __half2 wh = *reinterpret_cast<const __half2*>(&wp);
                const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                const float2 wf = __half22float2(wh);
                const float2 xf = __half22float2(xh);
                sum = fmaf(wf.x, xf.x, sum);
                sum = fmaf(wf.y, xf.y, sum);
            }
        };
        for (int64_t i = threadIdx.x; i < k8; i += blockDim.x) {
            const uint4 wv = w4[i];
            const uint4 xv = x4[i];
            acc_pair(wv.x, xv.x);
            acc_pair(wv.y, xv.y);
            acc_pair(wv.z, xv.z);
            acc_pair(wv.w, xv.w);
        }
    } else {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            float wv, xv;
            if constexpr (kBf16) {
                wv = __uint_as_float((uint32_t) w_row[k] << 16);
                xv = __uint_as_float((uint32_t) x_row[k] << 16);
            } else {
                wv = __half2float(*reinterpret_cast<const __half*>(&w_row[k]));
                xv = __half2float(*reinterpret_cast<const __half*>(&x_row[k]));
            }
            sum = fmaf(wv, xv, sum);
        }
    }
#if defined(__HIP_DEVICE_COMPILE__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_GEMM_DPP(v, m) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), (m), 0xf, 0xf, true))
    sum += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(sum), __float_as_int(sum), 0x76543210u, 0xfedcba98u, false, false));
    sum += STRATA_GEMM_DPP(sum, 0x168); sum += STRATA_GEMM_DPP(sum, 0x164);
    sum += STRATA_GEMM_DPP(sum, 0x162); sum += STRATA_GEMM_DPP(sum, 0x161);
    __shared__ __align__(16) float wsum[8];
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float s = wsum[threadIdx.x];
        s += STRATA_GEMM_DPP(s, 0x164); s += STRATA_GEMM_DPP(s, 0x162); s += STRATA_GEMM_DPP(s, 0x161);
        if (threadIdx.x == 0) {
            float* dst = Y + t * ldy + n;
            *dst = (beta == 0.0f) ? s : fmaf(beta, *dst, s);
        }
    }
    __syncthreads();
#undef STRATA_GEMM_DPP
#else
    __shared__ __align__(16) float smem[256];
    smem[threadIdx.x] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float* dst = Y + t * ldy + n;
        *dst = (beta == 0.0f) ? smem[0] : fmaf(beta, *dst, smem[0]);
    }
    __syncthreads();
#endif
    }
    }
}
#endif
namespace {
#ifdef STRATA_USE_HIP
struct WmmaEnvFlags {
    bool wmma_v2;
    bool wmma_on;
    bool wmma_bf16_on;
};
// Uses active ScopedRunEnv snapshot when present; caches fallback std::getenv once per process.
WmmaEnvFlags wmma_gemm_flags() {
    if (const auto* snap = strata::prefill::env_cfg::active_run_env()) {
        return {snap->wmma_v2, snap->wmma_on, snap->wmma_bf16_on};
    }
    const WmmaEnvFlags cached = []() -> WmmaEnvFlags {
        const char* wmma_v = std::getenv("STRATA_WMMA_GEMM");
        const bool explicit_off = (wmma_v && wmma_v[0] == '0' && wmma_v[1] == '\0');
        const char* wmma_v2_env = std::getenv("STRATA_WMMA_GEMM_V2");
        const bool v2 = (wmma_v2_env && parse_int_safe(wmma_v2_env, 0) > 0);
        bool on = (wmma_v && wmma_v[0] != 0 && wmma_v[0] != '0') || v2;
        if (!on && !explicit_off) {
            const char* wmma_sw = std::getenv("STRATA_RDNA3_WMMA_SWIZZLE");
            on = (wmma_sw && parse_int_safe(wmma_sw, 0) > 0);
        }
        bool bf16_on = true;
        if (on) {
            const char* bf16_v = std::getenv("STRATA_WMMA_BF16");
            bf16_on = !bf16_v || (bf16_v[0] != 0 && bf16_v[0] != '0');
        }
        return {v2, on, bf16_on};
    }();
    return cached;
}
struct PfGemmEnv {
    bool pf_on;
    bool pad_on;
    int64_t min_t;
};
PfGemmEnv pf_gemm_env() {
    if (const auto* snap = strata::prefill::env_cfg::active_run_env()) {
        return {snap->pf_gemm_on, snap->pf_pad_on, snap->pf_switch_min_t};
    }
    const PfGemmEnv cached = []() -> PfGemmEnv {
        const char* pf_v = std::getenv("STRATA_PF_GEMM");
        const char* pad_v = std::getenv("STRATA_PF_PAD");
        const char* min_v = std::getenv("STRATA_PF_SWITCH_MIN_T");
        return {pf_v && pf_v[0] == '1', pad_v && pad_v[0] == '1', parse_i64_safe(min_v, 0)};
    }();
    return cached;
}
#endif
#if defined(__HIPCC__)
template <bool kBf16>
void hip_cublas_gemm_or_fallback(void* handle, void* stream, const uint16_t* X, const uint16_t* W, float* Y,
                                 int64_t T, int64_t N, int64_t K, int64_t ldy, int64_t ldx, float beta) {
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;
    static std::atomic<bool> rocblas_broken{false};
    const float alpha = 1.0f;
    const int64_t ldx_eff = ldx ? ldx : K;
    const bool dims_fit_i32 = (N <= INT_MAX && T <= INT_MAX && K <= INT_MAX && ldy <= INT_MAX && ldx_eff <= INT_MAX);
    cublasStatus_t st = HIPBLAS_STATUS_INTERNAL_ERROR;
    bool attempted = false;
    if (handle != nullptr && dims_fit_i32 && !rocblas_broken.load(std::memory_order_acquire)) {
        attempted = true;
        constexpr auto kType = kBf16 ? CUDA_R_16BF : CUDA_R_16F;
        st = cublasGemmEx((cublasHandle_t) handle, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                          kType, (int) K, X, kType, (int) ldx_eff, &beta, Y, CUDA_R_32F, (int) ldy,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (st != CUBLAS_STATUS_SUCCESS && K > 0) {
        if (attempted && !rocblas_broken.exchange(true, std::memory_order_acq_rel)) {
            (void) hipGetLastError();
            std::fprintf(stderr,
                         "prefill gemm: rocBLAS %s cublasGemmEx failed (status %d) for N=%lld T=%lld K=%lld; "
                         "switching fallback to HIP kernel\n",
                         kBf16 ? "BF16" : "F16", (int) st, (long long) N, (long long) T, (long long) K);
        }
        const unsigned grid_x = static_cast<unsigned>(std::min<int64_t>(N, 65535));
        const unsigned grid_y = static_cast<unsigned>(std::min<int64_t>(T, 65535));
        dim3 grid(grid_x, grid_y);
        hip_gemm_fallback_kernel<kBf16><<<grid, 256, 0, (cudaStream_t) stream>>>(X, W, Y, T, N, K, ldy, ldx_eff, beta);
        return;
    }
    ck(st, kBf16 ? "cublasGemmEx" : "cublasGemmEx f16");
    STRATA_ABSORB_HIPBLAS_STICKY(kBf16 ? "cublasGemmEx" : "cublasGemmEx f16");
}
#endif
}  // namespace

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool x_f16) {
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1 / STRATA_WMMA_GEMM_V2=1 / STRATA_RDNA3_WMMA_SWIZZLE=1; STRATA_WMMA_BF16=0
    // excludes bf16): RDNA3 / RDNA3.5 WMMA dense GEMM, before hipBLASLt; dynamic std::getenv for A/B switches.
    if (!f16_io_ && !x_f16 && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f)) {
        const WmmaEnvFlags wf = wmma_gemm_flags();
        if (wf.wmma_on && wf.wmma_bf16_on && strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
    // RDNA3 (gfx1101) BF16 WMMA PFG GEMM & N=1 batched dot (STRATA_PF_BF16_WMMA / STRATA_PF_BF16_N1, default ON):
    // replaces slow rocBLAS MT64x32x8 (~7.4 TFLOPS) and rocblas_gemvt_kernel (34.8 ms JIT + 5.3 ms GPU).
    if (!f16_io_ && !x_f16 && ((T >= 64 && N >= 64) || N == 1) && K >= 64 && (K % 64) == 0 && (beta == 0.0f || beta == 1.0f) &&
        strata_pf_gemm_bf16_ld(X, ldx > 0 ? ldx : K, W, K, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_) {   // X is the FP16 image (set_act_f16); W goes through the dequantization scratch as FP16
        // the only accumulating BF16 product is the BF16X2 low part, which bf16x2_mode() turns off with this path
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const uint16_t* const Xu = (ldx > 0 && ldx != K) ? unpad_x(X, T, K, ldx) : X;
        const int64_t rows = (scratch_ != nullptr && scratch_elems_ > 0) ? std::min<int64_t>(N, scratch_elems_ / K) : 0;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (std::min)(rows, N - r0);
            const int64_t elems = n * K;
            const unsigned blocks = std::max<unsigned>(1u, static_cast<unsigned>(std::min<int64_t>(1024, (elems + 255) / 256)));
            bf16_to_f16_rows<<<blocks, 256, 0, (cudaStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, elems);
            f16_inplace(Xu, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
#endif
#if !defined(__HIPCC__)
    const float alpha = 1.0f;
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
#if defined(__HIPCC__)
    // a padded X (STRATA_PF_PAD, ldx > K) keeps the native call: the widening copies contiguous rows
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;
#endif
#if !defined(__HIPCC__)
#if defined(STRATA_EXPERIMENTAL_SM60)
    constexpr bool kPascalPath = true;
#else
    constexpr bool kPascalPath = false;
#endif
    if (const int path = K > 0 ? bf16_path() : 0; (path == 1 && N > 1 && beta == 0.0f) || (path == 2 && kPascalPath)) {
        // FP16 (path 1) or FP32 (path 2, Pascal) copies of the weight and of X, converted in tiles.  Issue #1757: when
        // the buffers did not fit in the VRAM that was left (a stage of a layer split keeps ~100 MiB), this fell through
        // to the raw BF16 cuBLAS call, which a Pascal card answers with CUBLAS_STATUS_INTERNAL_ERROR (14).  Now the
        // weight is converted in tiles of N rows (the whole weight when it fits, as before) and X in slices; a card with
        // no room even for a tile says so.  A single output row stays cuBLAS's GEMV for path 1 (faster than the
        // conversions).  Every tile is a disjoint block of Y, so each gets the caller's beta.
        const int mult = path == 2 ? 2 : 1;   // 2-byte elements per converted value
        int64_t w_rows = N;
        int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        bool fit = false;
        for (;;) {
            const int64_t max_rows = std::numeric_limits<int64_t>::max() / ((int64_t) mult * K);
            if (w_rows <= max_rows && x_rows <= max_rows &&
                grow(tc_w_, tc_w_elems_, (int64_t) mult * w_rows * K, (cudaStream_t) stream_) &&
                grow(tc_x_, tc_x_elems_, (int64_t) mult * x_rows * K, (cudaStream_t) stream_)) { fit = true; break; }
            if (w_rows <= 64 && x_rows <= 64) break;
            w_rows = std::max<int64_t>(std::min<int64_t>(w_rows, 64), w_rows / 2);
            x_rows = std::max<int64_t>(std::min<int64_t>(x_rows, 64), x_rows / 2);
        }
        if (!fit && path == 2) {   // Pascal has no BF16 cuBLAS call to fall back to; Volta keeps its raw one below
            std::fprintf(stderr, "prefill gemm: no GPU memory left for the %s conversion buffers of a %lld x %lld BF16 weight "
                                 "(Pascal cards run the BF16 products through them); free VRAM on this card: raise "
                                 "--vram-reserve-mib, lower --max-context or --kv-resident, or give it fewer layers\n",
                         "FP32", (long long) N, (long long) K);
            std::exit(1);
        }
        if (fit) {
            for (int64_t n0 = 0; n0 < N; n0 += w_rows) {
                const int64_t nn = std::min<int64_t>(w_rows, N - n0);
                if (path == 2) {
#if defined(STRATA_EXPERIMENTAL_SM60)
                    float* const wf = reinterpret_cast<float*>(tc_w_);
                    float* const xf = reinterpret_cast<float*>(tc_x_);
                    bf16_to_f32(W + n0 * K, wf, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        bf16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                        ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) nn, (int) n, (int) K, &alpha,
                                       wf, (int) K, xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy),
                           "cublasSgemm (bf16 on Pascal)");
                    }
#endif
                } else {
                    bf16_to_f16(W + n0 * K, tc_w_, nn * K, (cudaStream_t) stream_);
                    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                        const int64_t n = std::min<int64_t>(x_rows, T - t0);
                        if (x_f16) {   // already the converted values (the same slices: the same GEMMs)
                            f16(X + t0 * K, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        } else {
                            bf16_to_f16(X + t0 * K, tc_x_, n * K, (cudaStream_t) stream_);
                            f16(tc_x_, tc_w_, Y + t0 * ldy + n0, n, nn, K, ldy, beta);
                        }
                    }
                }
            }
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (x_f16) {   // not the tensor-core path after all (one output row, or no room): X back to BF16, a slice at a time
        const int64_t x_rows = std::max<int64_t>(1, std::min<int64_t>(T, kXSliceElems / K));
        if (!grow(tc_x_, tc_x_elems_, x_rows * K, (cudaStream_t) stream_)) {
            std::fprintf(stderr, "prefill gemm: no GPU memory for converting an FP16 image back to BF16\n");
            std::exit(1);
        }
        for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
            const int64_t n = std::min<int64_t>(x_rows, T - t0);
            f16_to_bf16_kernel<<<(unsigned) ((n * K + 255) / 256), 256, 0, (cudaStream_t) stream_>>>(
                reinterpret_cast<const __half*>(X + t0 * K), tc_x_, n * K);
            bf16(tc_x_, W, Y + t0 * ldy, n, N, K, ldy, beta, 0, false);
        }
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, !x_f16, W, -2, W, true, Y, T, N, K, ldy, beta, (cudaStream_t) stream_, nullptr, nullptr,
                       nullptr)) {
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                bf16(X + T_al * K, W, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx, x_f16);
            }
            return;
        }
    }
#endif
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
#if defined(__HIPCC__)
    hip_cublas_gemm_or_fallback<true>(handle_, stream_, X, W, Y, T, N, K, ldy, ldx, beta);
#else
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       "cublasGemmEx");
    STRATA_ABSORB_HIPBLAS_STICKY("cublasGemmEx");
#endif
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta, int64_t* pfg_ld) {
    if (pfg_ld) *pfg_ld = 0;
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;
    if (ldy <= 0) ldy = N;
#ifdef STRATA_USE_HIP
    // #313 (opt-in STRATA_WMMA_GEMM=1 / STRATA_WMMA_GEMM_V2=1 / STRATA_RDNA3_WMMA_SWIZZLE=1): RDNA3 / RDNA3.5 WMMA
    // dense GEMM, before hipBLASLt (falls through when false); dynamic std::getenv for A/B switches.
    if (T >= 16 && (beta == 0.0f || beta == 1.0f)) {
        const WmmaEnvFlags wf = wmma_gemm_flags();
        if (wf.wmma_v2 && strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
        if (T >= 64 && N >= 512 && K >= 32 && (K % 32 == 0)) {
            const PfGemmEnv pf = pf_gemm_env();
            if (pf.pf_on && T >= pf.min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
                if (pfg_ld) *pfg_ld = K;
                return;  // S23: opt-in
            }
        }
        if (wf.wmma_on && !wf.wmma_v2 && strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
#endif
#if defined(__HIPCC__)
    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }
#endif
#if !defined(__HIPCC__)
    const float alpha = 1.0f;
#endif
#if defined(__HIPCC__) && defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_EXPERIMENTAL_SM60)
    // Pascal, STRATA_DENSE_F32=1: cublasSgemm on FP32 copies (dense_f32_on above: where it is bitwise the FP16 call)
    if (const int64_t min_t = beta == 0.0f ? dense_f32_min_t(N, K) : 0;
        min_t > 0 && T >= min_t && dense_f32_on() &&
        T <= (std::numeric_limits<int64_t>::max() - (kXSliceElems - 1)) / K &&
        N <= std::numeric_limits<int64_t>::max() / (2 * K)) {
        const int64_t n_sl = (T * K + kXSliceElems - 1) / kXSliceElems;   // even slices of at most 64 MiB as fp32
        const int64_t x_rows = (T - 1) / n_sl + 1;
        const bool x_ok = x_rows <= std::numeric_limits<int64_t>::max() / (2 * K);
        // grow() frees a buffer an earlier GEMM on this stream may still read
        if (x_ok && ((tc_w_ != nullptr && tc_w_elems_ < 2 * N * K) || (tc_x_ != nullptr && tc_x_elems_ < 2 * x_rows * K))) {
            (void) sync_stream_query_first((cudaStream_t) stream_);
        }
        if (x_ok && grow(tc_w_, tc_w_elems_, 2 * N * K) && grow(tc_x_, tc_x_elems_, 2 * x_rows * K)) {
            static bool said = false;
            if (!said) {
                said = true;
                std::fprintf(stderr, "prefill gemm: the dense projections' FP16 GEMMs run as cublasSgemm on FP32 copies "
                                     "(STRATA_DENSE_F32=1; gemm_f32_parity checks the bits against this cuBLAS)\n");
            }
            float* const wf = reinterpret_cast<float*>(tc_w_);
            float* const xf = reinterpret_cast<float*>(tc_x_);
            f16_to_f32(W, wf, N * K, (cudaStream_t) stream_);
            for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
                const int64_t n = std::min<int64_t>(x_rows, T - t0);
                f16_to_f32(X + t0 * K, xf, n * K, (cudaStream_t) stream_);
                ck(cublasSgemm((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf, (int) K,
                               xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
                   "cublasSgemm (FP16 operands, STRATA_DENSE_F32)");
            }
            return;
        }
        cudaGetLastError();   // no room for the copies: the FP16 call below
    }
#endif
#if defined(__HIPCC__)
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;
#endif
#if !defined(__HIPCC__)
    const auto f16_gemm = [&](cublasGemmAlgo_t algo) {
        return cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha,
                            W, CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                            CUBLAS_COMPUTE_32F, algo);
    };
    // Issue #1650: with a second CUDA device initialized in the process, cuBLAS 12 answers the default algorithm of a
    // few shapes - narrow ones, and the set moves with K - with CUBLAS_STATUS_INTERNAL_ERROR; a fixed algorithm keeps
    // a kernel that state does not break.  Only the shapes that fail are moved (the failing call itself is harmless);
    // the wide shapes, for which the fixed algorithms are markedly slower, stay on the default.
    const int64_t shape = ((int64_t) K << 32) | (uint32_t) N;
    cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT;
    for (int i = 0; i < f16_algo_n_; ++i)
        if (f16_algo_shape_[i] == shape) { algo = CUBLAS_GEMM_ALGO2; break; }
    cublasStatus_t st = f16_gemm(algo);
    if (st == CUBLAS_STATUS_INTERNAL_ERROR && algo == CUBLAS_GEMM_DEFAULT) {
        if (f16_algo_n_ < kF16AlgoSlots) f16_algo_shape_[f16_algo_n_++] = shape;
        st = f16_gemm(CUBLAS_GEMM_ALGO2);
    }
    ck(st, "cublasGemmEx f16");
#else
    hip_cublas_gemm_or_fallback<false>(handle_, stream_, X, W, Y, T, N, K, ldy, 0, beta);
#endif
}

#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y || !scratch_) return false;
    if (type == 8 && strata::kernels::native_q8_0_is_inplace(W)) return false;
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    const auto* snap = strata::prefill::env_cfg::active_run_env();
    bool enabled = false;
    if (snap != nullptr) {
        enabled = snap->dense_mmq_on;
    } else {
        const bool cached = []() {
            const char* e_mmq = std::getenv("STRATA_DENSE_MMQ");
            return e_mmq != nullptr && e_mmq[0] == '1';
        }();
        enabled = cached;
    }
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    // K must be a multiple of 256: llama.cpp's MMQ loads the weights in 256-value K chunks, and the
    // chunk past a partial row reads past the row (the next row's bytes - or, for the last weight
    // row, bytes past the tensor, which no caller guarantees to be zeros). The MoE path is safe
    // because its gather buffers carry a zeroed tail; a dense tensor is passed as-is, so a K that
    // is not a full chunk multiple (e.g. the 640-value shared-expert down: 20 blocks of 32) stays on
    // the dequantize + cuBLAS path.
    if (T <= 0 || N <= 0 || K <= 0 || K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);   // FP32 activations for a chunk fit in the FP16 dequant scratch
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    // The row table is read past its end by llama.cpp's MMQ (mul_mat_q: a whole J-column tile from the start of each tile, J up to 128; the stream-k fixup:
    // up to roundup(max_rows, J) from the expert's first row): kRows + the margin of mmq_ids_margin.hpp (max_rows <= kRows), the identity written over all of it.
    // Exact, with only the 256 bytes of the bounds after it, a tile of 112 columns on a full chunk read 384 bytes past the table, 128 past the allocation.
    const size_t ids_rows = (size_t) mmq::mmq_ids_table_rows((uint64_t) kRows, (uint64_t) kRows);
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up(ids_rows * 4);
    if (!mmq_buf_ || !mmq_ctx_) {
        if (!mmq_buf_ && cudaMalloc(&mmq_buf_, bounds_off + 256) != cudaSuccess) {
            (void) cudaGetLastError();
            mmq_failed_ = true;
            return false;
        }
        if (!mmq_ctx_) {
            mmq::Context* ctx_new = new (std::nothrow) mmq::Context();
            if (!ctx_new) {
                (void) cudaFree(mmq_buf_);
                mmq_buf_ = nullptr;
                mmq_failed_ = true;
                return false;
            }
            mmq_ctx_ = ctx_new;
        }
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), (int64_t) ids_rows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif
void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
#if defined(__HIPCC__)
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W || !Y) return;
    if (ldy <= 0) ldy = N;
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX / 2) {
        std::fprintf(stderr, "prefill gemm: f16_inplace dimensions exceed int32 limits (T=%lld N=%lld K=%lld ldy=%lld)\n",
                     (long long) T, (long long) N, (long long) K, (long long) ldy);
        std::exit(1);
    }
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);   // the table's kernel for this shape, if any
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "cublasGemmEx f16 out");
    }
    const auto* snap = strata::prefill::env_cfg::active_run_env();
    const bool dbg_nan_fallback = (std::getenv("STRATA_DBG_NAN") != nullptr);
    const bool dbg_nan = snap != nullptr ? snap->dbg_nan_set : dbg_nan_fallback;
    widen_rows_f16<<<(unsigned) T, 256, 0, (cudaStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {   // debug only: a sync per GEMM
        unsigned long long bad = 0, zero_count = 0;
        const hipStream_t hs = (hipStream_t) stream_;
        if (hipMemcpyFromSymbolAsync(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad, 0, hipMemcpyDeviceToHost, hs) == hipSuccess &&
            sync_stream_query_first(hs) && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)\n",
                         bad, (long long) T, (long long) N, (long long) K);
            if (hipMemcpyToSymbolAsync(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count, 0, hipMemcpyHostToDevice, hs) != hipSuccess) {
                (void) hipGetLastError();
            }
        }
    }
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy;
#endif
}

bool Gemm::native_shared_pfg(const uint16_t* x, const void* gate, const void* up, uint16_t* h,
                             int64_t t, int64_t n, int64_t k, int64_t* eligible_ld) {
    if (eligible_ld) *eligible_ld = 0;
#if defined(__HIP_PLATFORM_AMD__)
    const bool w5_wmma_on = strata::prefill::wmma_asm_w5::swift_asm_wmma_pf_w5_enabled() &&
                            strata::prefill::wmma_asm_w5::kDefaultNativeH11pTileContract.is_valid();
    const bool w4_longctx_on = strata::prefill::swift_longctx_w4::swift_longctx_w4_env_enabled();
    (void) w5_wmma_on; (void) w4_longctx_on;
    if (w4_longctx_on) {
        strata::prefill::swift_longctx_w4::TrimRingConfig trim_cfg{};
        trim_cfg.profile = strata::prefill::swift_longctx_w4::VramProfile::Display;
        const auto trim_dec = strata::prefill::swift_longctx_w4::evaluate_kvg_trim_budget(trim_cfg);
        (void) trim_dec;
    }
#endif
#if defined(STRATA_USE_HIP) && defined(STRATA_WMMA_GFX11) && !defined(STRATA_PREFILL_MMQ)
    const auto* snap = env_cfg::active_run_env();
    const bool enabled = snap != nullptr ? snap->shared_pfg_on : env_cfg::flag_default_off("STRATA_PF_SHARED_PFG");
    bool control = false;
    if (eligible_ld && !enabled) {
        if (snap != nullptr) {
            control = snap->shared_pfg_is_zero;
        } else {
            const bool cached = []() {
                const char* setting = std::getenv("STRATA_PF_SHARED_PFG");
                return setting != nullptr && std::strcmp(setting, "0") == 0;
            }();
            control = cached;
        }
    }
    if (t < shared_pfg::kMinTokens || (!enabled && !control)) return false;
    const PfGemmEnv pf = pf_gemm_env();
    const bool diag_on = snap != nullptr
        ? (snap->f16_range || snap->dbg_nan || snap->cold_trace)
        : (env_cfg::f16_range() || env_cfg::dbg_nan() || env_cfg::flag_default_off("STRATA_COLD_TRACE"));
    if (!pf.pf_on || t < pf.min_t || wmma_gemm_flags().wmma_v2 || f16_io_ || side_scratch_ || diag_on) return false;
    // Preserve a caller's weight-cache policy and all non-S23 dispatches.
    const bool cache_on = snap != nullptr
        ? (snap->w16_cache_set ? snap->w16_cache_nonzero : w16_auto_default_().load())
        : ([&]() {
            const int cached = []() {
                const char* cache = std::getenv("STRATA_PF_W16_CACHE_MIB");
                return cache != nullptr ? (std::strcmp(cache, "0") != 0 ? 1 : 0) : -1;
            }();
            return cached >= 0 ? (cached != 0) : w16_auto_default_().load();
          }());
    if (w16_budget_ > 0 || cache_on) return false;
    if (!shared_pfg::shape(t, n, k, scratch_elems_, pf.pad_on) || !x || !gate || !up || !h || !scratch_ ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(scratch_)) & 15u) != 0u ||
        ((reinterpret_cast<uintptr_t>(gate) | reinterpret_cast<uintptr_t>(up) | reinterpret_cast<uintptr_t>(h)) & 1u) != 0u ||
        !strata_pf_shared_pfg_available()) return false;
    const int64_t ld = shared_pfg::weight_stride(pf.pad_on);
    if (eligible_ld) *eligible_ld = ld;
    if (control) return false;
    uint16_t* const w_up = scratch_ + n * ld;
    constexpr int q8_0 = 8;
    // The reference's decoder handles plain and registered packed Q8_0.
    // Both images occupy separate slices of the existing GEMM scratch;
    // all readers and writers remain on the same ordered stream.
    if (pf.pad_on) {
        if (!strata::kernels::dequant_f16_ld(q8_0, gate, 0, n, k, ld, scratch_, stream_) ||
            !strata::kernels::dequant_f16_ld(q8_0, up, 0, n, k, ld, w_up, stream_)) {
            std::fprintf(stderr, "prefill: failed to decode shared Q8_0 PFG weight images\n");
            std::exit(1);
        }
    } else {
        strata::kernels::dequant_f16(q8_0, gate, 0, n, k, scratch_, stream_);
        strata::kernels::dequant_f16(q8_0, up, 0, n, k, w_up, stream_);
    }
    if (!strata_pf_shared_pfg_f16(x, scratch_, w_up, h, t, ld, stream_)) {
        std::fprintf(stderr, "prefill: failed to launch shared gate/up PFG SwiGLU\n");
        std::exit(1);
    }
    static std::atomic<bool> told{false};
    if (!told.exchange(true, std::memory_order_relaxed))
        std::fprintf(stderr, "strata prefill: paired shared PFG SwiGLU (%lld tokens, weight stride %lld)\n",
                     (long long)t, (long long)ld);
    return true;
#else
    (void) x; (void) gate; (void) up; (void) h; (void) t; (void) n; (void) k;
    return false;
#endif
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx, int64_t* pfg_ld) {
    if (pfg_ld) *pfg_ld = 0;
    if (T <= 0 || N <= 0 || K <= 0 || !X || !W_blocks || !Y) return;
#ifdef STRATA_USE_HIP
    // S23 (opt-in STRATA_PF_PAD=1, with STRATA_PF_GEMM=1 on chunks of STRATA_PF_SWITCH_MIN_T+ tokens): the weight
    // dequantized into the scratch with row stride K + 64 halves, so no 4 KB-multiple stride camps on the memory
    // channels (gemm_probe8: K 6144 19 -> 29 TFLOPS from W alone, 35 with X padded too).  Bitwise the same products.
    if (T >= 64 && N >= 512 && K >= 32 && (K % 32 == 0) && (beta == 0.0f || beta == 1.0f) &&
        (ldx <= 0 || (ldx >= K && (ldx % 8 == 0))) &&
        scratch_ != nullptr && K <= INT64_MAX - 64 && N <= scratch_elems_ / (K + 64)) {
        const PfGemmEnv pf = pf_gemm_env();
        // (strata_pf_padded_gemm_available(): the CURRENT device runs the padded gfx11 product.  On a gfx1151 + gfx1201 split the process-wide switch
        // is on for both stages; the gfx12 stage would dequantize the weight padded, find no product, and do it again unpadded below.)
        if (pf.pad_on && pf.pf_on && T >= pf.min_t && strata_pf_padded_gemm_available()) {
            const int64_t ldw = K + 64;
            if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_)) {
                const bool ran = strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_);
                if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
                if (ran) {
                    if (pfg_ld) *pfg_ld = ldw;
                    return;
                }
            }
        }
    }
#endif
    if (ldx > 0 && ldx != K) {
#ifdef STRATA_USE_HIP
        // X arrived padded but the weight cannot be (an i-quant without a strided dequant, or the scratch is too
        // small for N x (K + 64)): the weight unpadded, X read at its stride - the same products, the same bits.
        // Verify every slice meets strata_pf_gemm_f16_ld preconditions upfront so a trailing n < 512 slice can never
        // partially mutate Y (double-accumulating when beta == 1.0f) before falling back to unpad_x.
        const int64_t rows = (scratch_ != nullptr && scratch_elems_ > 0) ? (scratch_elems_ / K) : 0;
        const int64_t rem = rows > 0 ? (N % rows) : 0;
        bool ok = T >= 64 && N >= 512 && K >= 32 && (K % 32 == 0) && (beta == 0.0f || beta == 1.0f) &&
                  ldx >= K && (ldx % 8 == 0) && rows >= 512 && (rem == 0 || rem >= 512) &&
                  strata_pf_padded_gemm_available();
        if (ok) {
            if (ldy <= 0) ldy = N;
            for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
                const int64_t n = (N - r0 < rows) ? N - r0 : rows;
                strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
                ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
            }
            if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
            if (ok) return;
        }
#endif
        // Nothing took a padded X: the padded product is the gfx11 matrix cores' (STRATA_PF_PAD asks
        // strata_pf_padded_gemm_available() before padding now, so this is a stale producer or another card's
        // activation).  Copy the rows unpadded and run the ordinary paths - the same products, the same bits - rather
        // than ending the engine.
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_PREFILL_MMQ) && defined(__HIPCC__)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy)) return;
#endif
#if !defined(__HIPCC__)
    if (ggml_type == 40 && (ldx == 0 || ldx == K) &&
        strata::prefill::dense_fp4_tc::gemm_f16_nvfp4(X, W_blocks, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
#endif
#if !defined(__HIPCC__) && defined(STRATA_CUBLASLT_MXFP8)
    if ((ldx == 0 || ldx == K) && T >= 128 && N >= 128 && K >= 128 && (N & 15) == 0 && (K & 31) == 0 &&
        N <= scratch_elems_ / K && strata::prefill::mxfp8::enabled()) {
        auto* ms = static_cast<strata::prefill::mxfp8::State*>(mxfp8_state_);
        if (ms == nullptr) {
            ms = new strata::prefill::mxfp8::State();
            mxfp8_state_ = ms;
        }
        struct DeqCtx {
            int type;
            const void* w;
            int64_t n, k;
            void* st;
            void* side_ready;
            void* side_free;
            bool used_scratch = false;
        } dctx{ggml_type, W_blocks, N, K, stream_, side_scratch_ ? side_ready_[0] : nullptr,
               side_scratch_ ? side_free_[0] : nullptr, false};
        auto deq_fn = [](void* p, uint16_t* dst) -> bool {
            auto* c = static_cast<DeqCtx*>(p);
            if (c->side_ready) (void) cudaStreamWaitEvent((cudaStream_t) c->st, (cudaEvent_t) c->side_ready, 0);
            strata::kernels::dequant_f16(c->type, c->w, 0, c->n, c->k, dst, c->st);
            c->used_scratch = true;
            return true;
        };
        if (ms->init(workspace_, ws_bytes_) &&
            ms->run_16(X, false, W_blocks, ggml_type, nullptr, false, Y, T, N, K, ldy, beta, (cudaStream_t) stream_,
                       deq_fn, &dctx, scratch_)) {
            if (dctx.used_scratch && dctx.side_free)
                (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
            const int64_t T_al = T & ~15ll;
            const int64_t T_rem = T - T_al;
            if (T_rem > 0) {
                const int64_t ldy_eff = ldy > 0 ? ldy : N;
                native(X + T_al * K, ggml_type, W_blocks, Y + T_al * ldy_eff, T_rem, N, K, ldy, beta, ldx);
            }
            return;
        }
        if (dctx.used_scratch && dctx.side_free)
            (void) cudaEventRecord((cudaEvent_t) dctx.side_free, (cudaStream_t) stream_);
    }
#endif
    // The FP16 weight kept on the device after its first dequant (enabled on both CUDA and RX 7800 XT HIP).  NOT bit-exact against the uncached sliced form on every
    // card (see the default below): off unless STRATA_PF_W16_CACHE_MIB is set.  When on it is sized by the card, never by the user.  It takes only VRAM nobody else holds: a weight is
    // cached while the card keeps kW16AutoReserve free afterwards (the MTP prompt capture, the batch windows and a long
    // prompt's buffers are allocated later, out of that room; a replica with 309 MiB free ran out of memory at 14K tokens),
    // so a card whose expert cache fills it caches nothing and a card with room (all experts resident) caches what the
    // prompt path uses (~6 GB for Qwen3.8).  STRATA_PF_W16_CACHE_MIB=N is an explicit budget (2 GiB kept free, as before),
    // =0 turns it off.
    if (w16_budget_ < 0) {
        int w16_dev = -1;
        (void) cudaGetDevice(&w16_dev);
        w16_device_reserve_ = w16_device_reserve_mib(w16_dev) << 20;
        if (const char* dr = std::getenv("STRATA_PF_W16_DEVICE_RESERVE_MIB")) {
            w16_device_reserve_ = std::clamp<int64_t>(parse_i64_safe(dr, 0), 0, 1ll << 30) << 20;
        }
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            // STRATA_PF_W16_CACHE_MIB=auto (tester switch, round0212 item 7): the automatic sizing - weights are cached while the card
            // keeps kW16AutoReserve free afterwards, so a card whose expert cache fills it caches nothing.  Not bit-exact (see below),
            // so it is not the default until the owner says yes.
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            const int64_t mib = std::clamp<int64_t>(parse_i64_safe(v, 0), 0, 1ll << 30);
            w16_budget_ = mib << 20;
            w16_reserve_ = 2ll << 30;
        } else {
            // INT3 turned the default off (11-01) because gemm_dequant_side_parity failed with it on sm_86 / sm_120 / sm_121.  That test builds its Gemm
            // with a 10.5 M-element scratch, smaller than four of its weights, so uncached those take the sliced path (several GEMMs) and cached they
            // take one full-N GEMM: not the engine.  The engine's scratch is GEMM_SCRATCH = 32 M elements and every dense projection of Qwen3.8
            // (largest attn_q, 31.5 M) fits it, so cached and uncached are the same GEMM on the same FP16 values (gemm_w16_parity: the engine's scratch,
            // shapes and types, bitwise).  Round0212 item 7: on when the engine says so (set_w16_auto_default: Linux CUDA with batch slots), else off
            // as in v0.2.9.  It takes only VRAM beyond kW16AutoReserve, so a card whose expert cache fills it caches nothing.  =0 turns it off.
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
            w16_reserve_ = kW16AutoReserve;
        }
    }
    if (w16_budget_ > 0 && !side_scratch_) {
        const bool bytes_ok = (N <= (INT64_MAX / 2) / K);
        const int64_t bytes = bytes_ok ? (N * K * 2) : 0;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr && bytes_ok && bytes > 0 && w16_used_ <= w16_budget_ - bytes) {
            size_t fb = 0, tb = 0;
            const bool info_ok = cudaMemGetInfo(&fb, &tb) == cudaSuccess;
            const auto add = strata::prefill::w16_cache_add_decision(
                true, info_ok ? (int64_t) fb : 0, bytes, w16_device_reserve_, w16_reserve_);
            if (info_ok && add.allow_add && cudaMalloc((void**) &cw, (size_t) bytes) == cudaSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw});
                w16_used_ += bytes;
            } else {
                (void) cudaGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (add.effective_reserve_bytes >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;   // out of room: stop trying
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
    if (scratch_ == nullptr || scratch_elems_ < K) {
        std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K);
        std::exit(1);
    }
    if (N > scratch_elems_ / K) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        // the side stream's next dequant into scratch_ waits for these slices' reads and writes of it
        if (side_scratch_) (void) cudaEventRecord((cudaEvent_t) side_free_[0], (cudaStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        // STRATA_DEQUANT_SIDE: the dequant on the side stream, into the scratch the compute stream read last but one.
        // free[cur] -> dequant -> ready[cur] -> GEMM -> free[cur] orders the dequant after the GEMM that last read
        // this scratch and the GEMM after the dequant that filled it, so every read and write of a scratch is where
        // the serial form had it - the same kernels, the same bits - and the dequant runs while the kernels queued
        // ahead of this GEMM do.
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        (void) cudaStreamWaitEvent((cudaStream_t) side_stream_, (cudaEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, side_stream_);
        (void) cudaEventRecord((cudaEvent_t) side_ready_[side_cur_], (cudaStream_t) side_stream_);
        (void) cudaStreamWaitEvent((cudaStream_t) stream_, (cudaEvent_t) side_ready_[side_cur_], 0);
        f16(X, s, Y, T, N, K, ldy, beta);
        (void) cudaEventRecord((cudaEvent_t) side_free_[side_cur_], (cudaStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta, pfg_ld);
}

}  // namespace strata::prefill
