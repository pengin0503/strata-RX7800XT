// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/prefill/swift_embedding.hpp"
#if !defined(__HIP_PLATFORM_AMD__)
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#endif
#include "strata/core/defaults_026.hpp"
#include "strata/core/expert_nibble.hpp"
#if defined(STRATA_HIP_NIBBLE_MIRROR)
#include "strata/core/swift_nibble_mirror.hpp"
#endif
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#include "s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "iq_kernels requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#include "strata/core/hip_wave32_primitives.cuh"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#endif

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-common-tq.h"   // APR trellis types (agention llama.cpp fork)
#include "tq_lut_i8.cuh"       // int8 copy of the trellis codebook (one global scale) for the dp4a dot

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace strata::kernels {
// STRATA_HIP_WAVE32_KERNELS (CMake option, OFF by default; upstream PR #9510): opt-in wave32 HIP IQ2/IQ3
// decode kernel variants (SWAR sign negation, smaller IQ3 LDS staging without sign-mask tables, 24-bit scale
// multiplies, Wave32 DPP reductions, LDS-only barriers).  OFF (default, and every CUDA / gfx906 build) keeps
// the default kernels.
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_HIP_WAVE32_KERNELS) && STRATA_HIP_WAVE32_KERNELS
#define STRATA_IQ_W32 1
#if !defined(STRATA_IQ3_SWAR_NEG)
#define STRATA_IQ3_SWAR_NEG 1
#endif
#else
#define STRATA_IQ_W32 0
#endif
#if STRATA_IQ_W32 && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_IQ_W32_DPP 1
#else
#define STRATA_IQ_W32_DPP 0
#endif
#if STRATA_IQ_W32
// Carry-free branchless sign negation for IQ2/IQ3 codebooks on wave32 HIP (v_perm_b32 avoids quarter-rate v_mul_lo_u32).
__device__ __forceinline__ int iq_sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = __umul24(s4 & 0xFu, 0x00204081u) & 0x01010101u;
    const uint32_t m = __builtin_amdgcn_perm(0u, 0x0000FF00u, t);
    return (int) ((g ^ m) + t);
}
__device__ __forceinline__ uint32_t iq_ksigns8(uint32_t v) {
    const uint32_t sv = v & 0x7Fu;
    return sv | ((__popc(sv) & 1u) << 7);
}
// Exact signed 24-bit multiply (1-cycle v_mul_i32_i24 on RDNA vs 4-cycle v_mul_lo_u32) for IQ2/IQ3 sub-block scales.
__device__ __forceinline__ int iq_mul24(int a, int b) { return __mul24(a, b); }
#else
__device__ __forceinline__ int iq_mul24(int a, int b) { return a * b; }
#endif
#include "iq_kernels_vecdot.cuh"
#include "iq_kernels_split.cuh"
// Opt-in staging barrier helper from upstream PR #9510 (iq_sync_lds under STRATA_HIP_WAVE32_KERNELS, else __syncthreads).
__device__ __forceinline__ void iq_sync_lds_w32() {
#if STRATA_IQ_W32
    iq_sync_lds();
#else
    __syncthreads();
#endif
}
#include "iq_kernels_rowdot.cuh"
#include "iq_kernels_grouped.cuh"
#include "iq_kernels_expdec_quant.cuh"
#include "iq_kernels_dequant.cuh"
#include "iq_kernels_stream_ws.cuh"
#include "iq_kernels_nibble.cuh"

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
bool iq_old_kernels() { return g_old_kernels; }

bool iq_supported(int t) noexcept { return is_iq(t); }
// BF16 and Q6_K: embedding only (dq_dispatch has them; no expert or prompt-path kernels take them)
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 30 || t == 14; }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        case 144: return (size_t) (n / 128) * sizeof(block_tq2_t);   // APR trellis types
        case 145: return (size_t) (n / 128) * sizeof(block_tqk6);
        case 146: return (size_t) (n / 128) * sizeof(block_tqk7);
        case 147: return (size_t) (n / 128) * sizeof(block_tqp5);
        case 148: return (size_t) (n / 128) * sizeof(block_tqp6);
        case 149: return (size_t) (n / 128) * sizeof(block_tqp7);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    if (n_rows <= 0 || n_cols <= 0 || (n_cols % 32) != 0 || !x || !y) return;
    const long long n = (long long) n_rows * n_cols;
    quantize_q8_1_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define STRATA_MMVQ(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        STRATA_MMVQ_FMTS(STRATA_MMVQ)
#undef STRATA_MMVQ
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n <= 0 || n % 256 != 0 || !src || !dst || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_f16: bad arguments\n"); std::exit(1); }
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(32, 4) embed_rows_kernel(
#else
__global__ void __launch_bounds__(32) embed_rows_kernel(
#endif
int ty, const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    const int t = blockIdx.y;
    const int64_t b = blockIdx.x;
    const int32_t tok = tokens[t];
    if (tok < 0) return;
    const uint8_t* row = table + (size_t) tok * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t) t * n_embd + b * QK_K, threadIdx.x);
}
}  // namespace

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (n_embd <= 0 || n_embd % 256 != 0 || n_tok > 65535 || !table || !tokens || !out || !embed_type_supported(t)) { std::fprintf(stderr, "iq_embed_rows: bad arguments\n"); std::exit(1); }
    embed_rows_kernel<<<dim3((unsigned) (n_embd / 256), (unsigned) n_tok), 32, 0, (cudaStream_t) stream>>>(
        t, (const uint8_t*) table, row_bytes, tokens, n_embd, out);
    check("iq_embed_rows");
}

#if defined(STRATA_USE_HIP) && defined(__linux__)
namespace {
// Existing per-format FP32 dequantization, now staged once in CTA LDS.
// One aligned 16-byte vector is loaded once and stored to four streams.
constexpr int kEmbedVec = int(strata::prefill::kSwiftEmbedCols / 4);
__device__ __forceinline__ void swift_embed_broadcast(uint4* out, uint4 v) {
#pragma unroll
    for (int h = 0; h < strata::prefill::kSwiftEmbedStreams; ++h) out[h * kEmbedVec] = v;
}

// A single Wave32 block owns one GGUF superblock; separate dispatch
// keeps every existing gather and CUDA caller unchanged.
template<bool Dedup>
__global__ void __launch_bounds__(32, 4) swift_embed_residual_kernel(
    int ty, const uint8_t* __restrict__ table, size_t row_bytes,
    const int32_t* __restrict__ tokens, uint4* __restrict__ out) {
    const unsigned t = blockIdx.y, b = blockIdx.x, lane = threadIdx.x;
    const int32_t tok = tokens[t];
    if constexpr (Dedup) { if (tok < 0) return; }
    __shared__ __align__(16) float tile[QK_K];
    dq_dispatch<float>(ty, table + size_t(tok) * row_bytes, b, tile, lane);
    STRATA_HIP_LDS_BARRIER();
    auto* dst = out + size_t(t) * strata::prefill::kSwiftEmbedStreams * kEmbedVec + b * (QK_K / 4);
    const auto* src = reinterpret_cast<const uint4*>(tile);
#pragma unroll
    for (unsigned i = lane; i < QK_K / 4; i += 32) swift_embed_broadcast(dst + i, src[i]);
}

__global__ void __launch_bounds__(128, 4) swift_embed_duplicates_kernel(const int32_t* __restrict__ tokens,
                                                                      uint4* __restrict__ out) {
    const unsigned t = blockIdx.x;
    const int32_t tok = tokens[t];
    if (tok >= 0) return;
    constexpr size_t stride = strata::prefill::kSwiftEmbedStreams * kEmbedVec;
    // This CTA only writes a non-anchor row; grid peers only read anchor
    // rows, already complete because the first launch used this stream.
    const auto* src = out + size_t(~tok) * stride;
    auto* dst = out + size_t(t) * stride;
#pragma unroll
    for (unsigned i = threadIdx.x; i < kEmbedVec; i += 128) swift_embed_broadcast(dst + i, src[i]);
}
} // namespace

void iq_embed_swift_residual(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t rows,
                            float* out, bool dedup, void* stream) {
    if (rows <= 0 || rows > strata::prefill::kSwiftEmbedMaxRows || !table || !tokens || !out ||
        (uintptr_t(out) & 15u) || !embed_type_supported(t) ||
        row_bytes != iq_row_bytes(t, strata::prefill::kSwiftEmbedCols)) {
        std::fprintf(stderr, "iq_embed_swift_residual: bad arguments\n");
        std::exit(1);
    }
    const dim3 grid(strata::prefill::kSwiftEmbedCols / QK_K, (unsigned)rows);
    const auto cs = (cudaStream_t)stream;
    const auto* src = static_cast<const uint8_t*>(table);
    auto* dst = reinterpret_cast<uint4*>(out);
    if (dedup) {
        swift_embed_residual_kernel<true><<<grid, 32, 0, cs>>>(t, src, row_bytes, tokens, dst);
        check("iq_embed_swift_residual dedup");
        swift_embed_duplicates_kernel<<<(unsigned)rows, 128, 0, cs>>>(tokens, dst);
        check("iq_embed_swift_residual expand");
    } else {
        swift_embed_residual_kernel<false><<<grid, 32, 0, cs>>>(t, src, row_bytes, tokens, dst);
        check("iq_embed_swift_residual");
    }
}
#endif

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n <= 0 || n % 256 != 0 || !src || !dst || !embed_type_supported(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst, nullptr);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* tail) {
    // checked like the other entry points: an unknown type used to leave `dst` unwritten, a wrong prompt and no error
    if (n_ff <= 0 || n_embd <= 0 || n_embd % 256 != 0 || !gate || !up || !dst || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_gu_f16: type %d / %lld\n", t, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, gate, up, per_row,
                                                                                           (__half*) dst, tail);
    check("iq_dequant_gu_f16");
}

// A bad block is a pack or caller error (expert_layout_load already refuses a block that does not divide the expert
// widths): it exits with a message, like check() does for a failed launch.
namespace {
void hadamard_bad_block(const char* what, int block, int64_t width) {
    std::fprintf(stderr, "%s: Hadamard block %d is not a power of two in [2, 1024] dividing the row width %lld "
                         "(hadamard.txt's block and the expert widths disagree)\n", what, block, (long long) width);
    std::exit(1);
}
constexpr int64_t kHadamardMaxRows = 65535;   // gridDim.y
bool hadamard_block_ok(int block, int64_t width) {
    return width > 0 && block >= 2 && block <= 1024 && (block & (block - 1)) == 0 && width % block == 0;
}
}  // namespace

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows", block, width);
    // gridDim.y is limited to 65535: a prompt chunk's T * K rows (16K tokens x 10 experts) go up in slices
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_kernel<float><<<dim3((unsigned) (width / block), (unsigned) n), block, block * sizeof(float),
                                      (cudaStream_t) stream>>>(x + r0 * width, y + r0 * width, width, signs,
                                                               1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows");
}

void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows_f16", block, width);
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {   // gridDim.y <= 65535, as in hadamard_rows
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_kernel<__half><<<dim3((unsigned) (width / block), (unsigned) n), block, block * sizeof(float),
                                       (cudaStream_t) stream>>>((const __half*) x + r0 * width, (__half*) x + r0 * width,
                                                                width, signs, 1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows_f16");
}

const float* hadamard_device_signs(const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    int dev = 0;
    const cudaError_t dev_err = cudaGetDevice(&dev);
    if (dev_err != cudaSuccess) {
        std::fprintf(stderr, "hadamard_device_signs: cudaGetDevice failed: %s\n", cudaGetErrorString(dev_err));
        std::exit(1);
    }
    struct LocalEntry {
        int dev = -1;
        const float* host = nullptr;
        int width = 0;
        float* ptr = nullptr;
    };
    static thread_local LocalEntry tl_cache;
    if (tl_cache.ptr != nullptr && tl_cache.dev == dev && tl_cache.host == host && tl_cache.width == width) {
        return tl_cache.ptr;
    }
    static std::mutex mu;
    static std::map<std::tuple<int, const float*, int>, float*> table;   // (device, host vector, width)
    std::lock_guard<std::mutex> lock(mu);
    float*& d = table[std::make_tuple(dev, host, width)];
    if (d == nullptr) {
        float* fresh = nullptr;
        cudaError_t err = cudaMalloc((void**) &fresh, (size_t) width * sizeof(float));
        if (err == cudaSuccess) {
            err = cudaMemcpy(fresh, host, (size_t) width * sizeof(float), cudaMemcpyHostToDevice);
            if (err != cudaSuccess) {
                cudaFree(fresh);
                fresh = nullptr;
            }
        }
        if (err != cudaSuccess || fresh == nullptr) {
            std::fprintf(stderr, "hadamard_device_signs: %s\n", cudaGetErrorString(err));
            std::exit(1);
        }
        d = fresh;
    }
    tl_cache = LocalEntry{dev, host, width, d};
    return d;
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    // a type without row bytes would make every row (and the up/down offsets) 0: refused, not run wrong
    return n_embd > 0 && n_ff > 0 && qg > 0 && qd > 0 && iq_row_bytes(gu_type, n_embd) > 0 && iq_row_bytes(d_type, n_ff) > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    // NVFP4: {s_gate, s_up, s_down, 0} after down (tools/iq_pack.py) whenever any projection is NVFP4; a mixed
    // expert's other projection has 1.0 there, so the kernels below multiply by it unconditionally
    if (gu_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

NativeExpertLayout native_expert_layout_nib(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    namespace nb = strata::core::nibble;
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.gu_nib = true;
    L.gu_row = (size_t) (nb::kItems * nb::kItemBytes);   // a row's codes (the scales and d follow all the codes)
    L.up_off = nb::kUpCodesOff;
    L.down_off = nb::kDownOff;
    L.bytes = nb::slot_bytes_for((uint64_t) n_embd * L.d_row);
    return L;
}

bool native_expert_nib_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#if STRATA_NIBBLE_KERNELS_BUILT
    namespace nb = strata::core::nibble;
    return nb::fmt_built(gu_type) && n_embd == nb::kNEmbd && n_ff == nb::kNFf && d_type != 40 &&
           native_expert_supported(gu_type, d_type, n_embd, n_ff);
#else
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
#endif
}

void native_expert_nib_set_variant(int v) {
#if STRATA_NIBBLE_KERNELS_BUILT
    g_nib_variant = v;
#else
    (void) v;
#endif
}

bool native_expert_nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
#if STRATA_NIBBLE_KERNELS_BUILT && !(defined(STRATA_HIP_NIBBLE_PARITY) || defined(STRATA_HIP_NIBBLE_MIRROR))
    cudaFuncAttributes a{};
    if (!nibx_launch(gu_type, v, dim3(80, 1), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &a)) return false;
    *regs = a.numRegs;
    *local_bytes = (int) a.localSizeBytes;
    *blocks_per_sm = g_nibx_occ;
    return true;
#else
    (void) v; (void) gu_type; (void) regs; (void) local_bytes; (void) blocks_per_sm;
    return false;
#endif
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}


#include "iq_kernels_amd_lds.cuh"
#include "iq_kernels_lds_fused.cuh"
#include "iq_kernels_i8_dispatch.cuh"
void native_expert_set_expdec(int on) { g_expdec = on < 0 ? -1 : (on ? 1 : 0); }
int native_expert_expdec() { return expdec_mode(); }
void native_expert_set_expdec_params(const NativeExpertExpdecParams& p) {
    if (p.gu_rows_per_lane > 0) g_expdec_r = p.gu_rows_per_lane;
    if (p.down_rows_per_lane > 0) g_expdec_dr = p.down_rows_per_lane;
    if (p.gu_min_blocks_per_sm > 0) g_expdec_minb = p.gu_min_blocks_per_sm;
    if (p.down_iq4_nl >= 0) g_expdec_d20 = p.down_iq4_nl;
    if (p.down >= 0) g_expdec_down = p.down;
    if (p.gu_rows_per_block >= 0) g_expdec_rb = p.gu_rows_per_block;
    if (p.down_rows_per_block >= 0) g_expdec_drb = p.down_rows_per_block;
    if (p.min_blocks > 0) g_expdec_minblk = p.min_blocks;
}
NativeExpertExpdecParams native_expert_expdec_params() {
    NativeExpertExpdecParams p;
    p.gu_rows_per_lane = expdec_r();
    p.down_rows_per_lane = expdec_dr();
    p.gu_min_blocks_per_sm = g_expdec_minb >= 4 ? 4 : 2;
    p.down_iq4_nl = g_expdec_d20 ? 1 : 0;
    p.down = expdec_down_on() ? 1 : 0;
    p.gu_rows_per_block = g_expdec_rb;
    p.down_rows_per_block = g_expdec_drb;
    p.min_blocks = g_expdec_minblk;
    return p;
}
bool native_expert_expdec_takes(const NativeExpertLayout& L, bool& gu, bool& down) {
    gu = expdec_gu_ok(L);
    down = expdec_down_ok(L);
    return gu || down;
}

namespace {
bool iq_cached_env_eq1(std::atomic<int>& cache, const char* name) noexcept {
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        v = env_eq1(name) ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

}  // namespace

#if STRATA_EXP_LAYOUTS
namespace {
bool iq3_parse_env_bool(const char* name, bool fallback) noexcept {
    const char* e = std::getenv(name);
    if (!e || e[0] == '\0') return fallback;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        for (; *a && *b; ++a, ++b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            if (ca != *b) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(e, "1") || eq_ci(e, "true") || eq_ci(e, "yes") || eq_ci(e, "on")) return true;
    if (eq_ci(e, "0") || eq_ci(e, "false") || eq_ci(e, "no") || eq_ci(e, "off")) return false;
    return fallback;
}
bool iq3_swar_neg_runtime() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        v = iq3_parse_env_bool("STRATA_IQ3_SWAR_NEG", STRATA_IQ3_SWAR_NEG != 0) ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}
bool iq3_nt_load_runtime() noexcept {
    return iq3_parse_env_bool("STRATA_RDNA3_NT_MOE_LOAD", STRATA_RDNA3_NT_MOE_LOAD != 0);
}
int iq3_lds_occ_runtime() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_IQ3_LDS_OCC");
        v = (e && e[0] == '3' && e[1] == '\0') ? 3 :
            (e && e[0] == '4' && e[1] == '\0') ? 4 : 2;
        cache.store(v, std::memory_order_relaxed);
    }
    return v;
}

template<typename LaunchFn>
void dispatch_iq3xxs_flags(LaunchFn&& fn) {
    const bool swar = iq3_swar_neg_runtime();
    const bool nt = iq3_nt_load_runtime();
    const int occ = iq3_lds_occ_runtime();
    auto run_occ = [&](auto swar_tag, auto nt_tag) {
#if defined(__HIP_PLATFORM_AMD__)
        if (occ == 4) { fn(swar_tag, nt_tag, std::integral_constant<int, 4>{}); return; }
        if (occ == 3) { fn(swar_tag, nt_tag, std::integral_constant<int, 3>{}); return; }
#else
        (void) occ;
#endif
        fn(swar_tag, nt_tag, std::integral_constant<int, 2>{});
    };
    if (swar) {
        if (nt) run_occ(std::true_type{}, std::true_type{});
        else    run_occ(std::true_type{}, std::false_type{});
    } else {
        if (nt) run_occ(std::false_type{}, std::true_type{});
        else    run_occ(std::false_type{}, std::false_type{});
    }
}

int gu_fused_occ_runtime() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_GU_FUSED_OCC");
        v = (e && e[0] == '3' && e[1] == '\0') ? 3 :
            (e && e[0] == '4' && e[1] == '\0') ? 4 : 2;
        cache.store(v, std::memory_order_relaxed);
    }
    return v;
}

int exp_mode_dec_runtime() noexcept {
    static std::atomic<int> cache{-2147483647 - 1};
    int v = cache.load(std::memory_order_relaxed);
    if (v == (-2147483647 - 1)) {
        v = env_int_or("STRATA_EXP_MODE_DEC", 0);
        if (v == (-2147483647 - 1)) v = 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v;
}

bool down_lds_n16_runtime() noexcept {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_DOWN_LDS_N16");
#if defined(__HIP_PLATFORM_AMD__)
        v = (e == nullptr || e[0] != '0') ? 1 : 0;
#else
        v = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 1 : 0;
#endif
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

inline bool gu_fused_n64_runtime() {
    static std::atomic<int> cache{-1};
    int v = cache.load(std::memory_order_relaxed);
    if (v < 0) {
        const char* e = std::getenv("STRATA_GU_FUSED_N64");
        v = (e && e[0] == '1' && !e[1]) ? 1 : 0;
        cache.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

template<int TG>
void launch_gu_fused_iq(dim3 gl, size_t sh, cudaStream_t s,
                        const unsigned long long* grp_ptr, const int32_t* grp_start,
                        const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                        const NativeExpertLayout& L, block_q8_1* hq, int lds_nt, bool qwen4_subwarp) {
    if constexpr (TG == 21 || TG == 22) {
        if (qwen4_subwarp && L.n_embd == 2048 && gu_fused_n64_runtime()) {
            native_gu_fused_n64_kernel<TG, (STRATA_IQ3_SWAR_NEG != 0), STRATA_LDS_DEFAULT_NT(TG), 4>
                <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt);
            return;
        }
    }
    const int occ = gu_fused_occ_runtime();
#if defined(__HIP_PLATFORM_AMD__)
    if (occ == 4) {
        native_gu_fused_kernel<TG, (STRATA_IQ3_SWAR_NEG != 0), STRATA_LDS_DEFAULT_NT(TG), 4>
            <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, qwen4_subwarp);
        return;
    }
    if (occ == 3) {
        native_gu_fused_kernel<TG, (STRATA_IQ3_SWAR_NEG != 0), STRATA_LDS_DEFAULT_NT(TG), 3>
            <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, qwen4_subwarp);
        return;
    }
#else
    (void) occ;
#endif
    native_gu_fused_kernel<TG><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, qwen4_subwarp);
}

void launch_gu_fused_iq3xxs(dim3 gl, size_t sh, cudaStream_t s,
                            const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_tok, const block_q8_1* X,
                            const NativeExpertLayout& L, block_q8_1* hq, int lds_nt, bool qwen4_subwarp) {
    if (qwen4_subwarp && L.n_embd == 2048 && gu_fused_n64_runtime()) {
        native_gu_fused_n64_kernel<18, (STRATA_IQ3_SWAR_NEG != 0), STRATA_LDS_DEFAULT_NT(18), 4>
            <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt);
        return;
    }
    dispatch_iq3xxs_flags([&](auto swar_tag, auto nt_tag, auto occ_tag) {
        native_gu_fused_kernel<18, decltype(swar_tag)::value, decltype(nt_tag)::value, decltype(occ_tag)::value>
            <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, qwen4_subwarp);
    });
}

void launch_down_lds_iq3xxs(dim3 gl, size_t sh, cudaStream_t s,
                            const unsigned long long* grp_ptr, const int32_t* grp_start,
                            const int32_t* n_groups, const int32_t* ent_dst, const block_q8_1* hq,
                            const NativeExpertLayout& L, float* out, int lds_nt, bool qwen4_subwarp) {
    dispatch_iq3xxs_flags([&](auto swar_tag, auto nt_tag, auto occ_tag) {
        native_down_lds_kernel<18, decltype(swar_tag)::value, decltype(nt_tag)::value, decltype(occ_tag)::value>
            <<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, qwen4_subwarp);
    });
}
}  // namespace
#endif

void native_expert_grouped(const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups,
                           int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                           int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    strata::dispatch::kernel(strata::dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);   // BW-MEASURE: one grouped expert call
    if (L.n_ff <= 0 || L.n_embd <= 0 || L.n_ff % 32 != 0) { std::fprintf(stderr, "native_expert_grouped: n_ff %lld\n", (long long) L.n_ff); std::exit(1); }
#if !defined(__HIP_PLATFORM_AMD__)
    // Blackwell sm_120/sm_121 Tensor Core NVFP4 grouped verify (T >= 2, cap_entries > 10):
    // single-token T=1 (cap_entries <= 10) stays on sub-warp row_dot_20_sub8 to avoid m16n8k16 N=8 padding.
    if (!g_grouped_v1 && cap_entries > 10 && L.gu_type == 40 && L.d_type == 40 && !L.gu_nib && L.had_block == 0 && g_exp_phase == 0 &&
        nvfp4_decode_sm120_available()) {
        const size_t f0 = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
        const size_t fa0 = (f0 + 255) & ~(size_t) 255;
        void* hq_ptr = (uint8_t*) scratch + 3 * fa0;
        if (nvfp4_decode_sm120_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok,
                                       cap_groups, cap_entries, x_q8_1, hq_ptr, out, stream)) {
            return;
        }
    }
#endif
    // (OWN-I8: this fallback no longer hands its calls to native_expert_i8: that kernel reads its own activation image, native_expert_i8_quantize's, and this call's rows are q8_1
    //  blocks.  The prompt path's MMQ groups, where the kernel was measured, quantize the image themselves.)
    cudaStream_t s = (cudaStream_t) stream;
    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    float* gate = (float*) scratch;
    float* up = (float*) ((uint8_t*) scratch + fa);
    float* h = (float*) ((uint8_t*) scratch + 2 * fa);
    block_q8_1* hq = (block_q8_1*) ((uint8_t*) scratch + 3 * fa);
    const auto* X = (const block_q8_1*) x_q8_1;
#if !STRATA_NIBBLE_KERNELS_BUILT
    if (L.gu_nib) {   // STRATA_EXPERT_NIBBLE's slots: the switch is refused at start in a build without the kernels
        std::fprintf(stderr, "native_expert_grouped: 4-bit gate/up slots are not built into this engine\n");
        std::exit(1);
    }
#endif
    // STRATA_EXPERT_NIBBLE (nib_layout): only the gate/up step below takes another kernel (launch_gu_nib, in place of
    // launch_gu); SwiGLU, the q8_1 quantization and the down rows (GGUF, at L.down_off) are the layout's own
    static std::atomic<int> v2_cache{-1};
    static std::atomic<int> tsum_cache{-1};
    const bool v2 = iq_cached_env_eq1(v2_cache, "STRATA_EXPERT_V2");
    if (v2 && !nib_layout(L) && L.had_block == 0 && L.tail_off == 0 && L.gu_type == 21 && L.d_type == 20 && L.n_embd == 2560 && L.n_ff == 640) {   // S26: see s26_gu_l_kernel
        // S26 STRATA_TSUM=1: the sums as one transposed butterfly per warp (s26_tsum.cuh; bitwise the same values)
        const bool ts = iq_cached_env_eq1(tsum_cache, "STRATA_TSUM");
        // (+ down rows' items spread evenly over the lanes, one load group: bitwise, harness 1.09-1.12x vs 1.03-1.06x;
        // the same for gate / up was 0.6-0.8x)
        if (ts) s26_launch_l<true, true, 4, 4, true, true, true, 1>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                             hq, out, (long long) cap_entries * L.n_ff);
        else s26_launch_l<true, true, 4, 4, true, true>(L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h,
                                                        hq, out, (long long) cap_entries * L.n_ff);
        check("native_expert_grouped (v2)");
        return;
    }
    // stream B: UD-Q4_K_XL's Q4_K / Q5_K gate/up and Q5_1 / Q8_0 down (see S27 above)
    // MODEL-UPDATE: on by default on gfx12 (every output the old kernels' bits; R9700, UD-Q4_K_XL decode, 5 interleaved
    // pairs: story +1.2% 5/5, code +0.8% 5/5, after 6K +0.2% 4/5) and, since round 0215, on Windows gfx1151 (below);
    // STRATA_EXPERT_V2K=0 turns it off, =1 turns it on elsewhere (not measured on other cards)
    static std::atomic<int> v2k_cache{-1};
    const bool v2k = iq_cached_env_eq1(v2k_cache, "STRATA_EXPERT_V2K");
    // Qwen3.6-35B-A3B (n_embd 2048, n_ff 512, Q4_K / Q5_K gate+up, Q5_K down): the same kernels, the geometry only sizes the grid
    const bool q36geo = L.n_embd == 2048 && L.n_ff == 512 && L.d_type == 13;
    if (v2k && L.had_block == 0 && L.tail_off == 0 && (L.gu_type == 12 || L.gu_type == 13) &&
        (((L.d_type == 7 || L.d_type == 8) && L.n_embd == 2560 && L.n_ff == 640) || q36geo)) {
        const bool ts = iq_cached_env_eq1(tsum_cache, "STRATA_TSUM");
        const long long nh = (long long) cap_entries * L.n_ff;
#define STRATA_V2K(G, D) s27_launch_ts<G, D>(ts, L, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, gate, up, h, hq, out, nh)
        if (q36geo) {
            // the gate/up of the V2K path (4 rows per warp, the chunk's activations in LDS) + SwiGLU/q8_1, and the old down kernel:
            // for n_ff 512 the new down kernel measured slower (15.1 vs 13.4 us per layer on gfx1201, R9700)
            const dim3 ggu((unsigned) (2 * L.n_ff / (GU_ROWS * 4)), (unsigned) cap_groups);
            if (L.gu_type == 12) s27_gu_kernel<12, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            else s27_gu_kernel<13, true, 4, false><<<ggu, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up);
            s26_swiglu_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, hq, nh);
            const dim3 gd((unsigned) ((L.n_embd + 7) / 8), (unsigned) cap_groups);
            launch_down<13>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
        }
        else if (L.gu_type == 12 && L.d_type == 7) STRATA_V2K(12, 7);
        else if (L.gu_type == 12) STRATA_V2K(12, 8);
        else if (L.d_type == 7) STRATA_V2K(13, 7);
        else STRATA_V2K(13, 8);
#undef STRATA_V2K
        check("native_expert_grouped (v2k)");
        return;
    }
    const bool v1 = g_grouped_v1;
    const int64_t gy = (v1 || grid_groups <= 0 || grid_groups > cap_groups) ? cap_groups : grid_groups;
    // gu_sub16_rows: launch_gu takes the 16-row (16-lane) kernel only for a split format whose rows have exactly 80 calls
    // (native_gu_multi_kernel: xb == 80 && nb * ipb == 80); every other row shape runs its full-warp rows, 8 a block, in
    // ONE pass over blockIdx.x, so a 16-row grid there computed only rows 0 .. n_ff - 1 (the gate) and never the up rows.
    // That was the case of Q8_0 gate/up (320 calls at 2560; UD-Q6_K_XL layer 2, the rt-q8 drafter) with STRATA_KQ_SPLIT=1;
    // the old test (qk != 128, not Q4_K / Q5_K) gives the same 16 / 8 as this one for every other split type (IQ*, Q2_0,
    // NVFP4: 80 calls; Q4_K / Q5_K / APR trellis: 160).
    const bool gu_sub16_rows = !g_old_kernels && !g_no_sub16_gu && gu_split(L.gu_type) &&
                               ((L.n_embd == 2560 && gu_calls(L.gu_type, L.n_embd) == 80) ||
                                (g_qwen4_subwarp && L.n_embd == 2048 && (L.n_ff & 7) == 0 && gu_calls(L.gu_type, L.n_embd) == 64));
    const int gu_rows = gu_sub16_rows ? 16 : GU_ROWS;
    const dim3 ggu((unsigned) ((2 * L.n_ff + gu_rows - 1) / gu_rows), (unsigned) gy);
#if STRATA_EXP_LAYOUTS
    // STRATA_EXP_MODE_DEC (opt-in, default 0): apply an EXP_MODE (e.g. 7) only on decode/verify windows (cap_entries <= 64)
    // so large prefill chunks keep the fast default path.
    const int exp_mode_dec = exp_mode_dec_runtime();
    const int em_raw = (exp_mode_dec > 0 && cap_entries <= 64) ? exp_mode_dec : exp_mode();
    const int em0 = (grid_groups > 0 && grid_groups < cap_groups) ? 0 : em_raw;
#endif
#if STRATA_EXP_LAYOUTS
    static std::atomic<int> exp8_dyn_nt_cache{-1};
    const bool exp8_dyn_nt = iq_cached_env_eq1(exp8_dyn_nt_cache, "STRATA_EXP8_DYN_LDS_NT");
    const int lds_nt = exp8_dyn_nt ? (cap_entries <= 10 ? 1 : (cap_entries <= 24 ? 2 : LDS_NT)) : LDS_NT;
    const bool fused_gu = !nib_layout(L) && L.had_block == 0 && em0 == 8 && L.n_embd <= 4096 &&
                          ((kExpLds16 && L.gu_type == 16) || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 20 ||
                           L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42 ||
                           L.gu_type == 8 || L.gu_type == 10 || L.gu_type == 11 || L.gu_type == 12 || L.gu_type == 13 ||
#ifdef STRATA_Q6K_EXPERTS
                           L.gu_type == 14 ||
#endif
                           L.gu_type == 40) &&
                          L.n_ff % 32 == 0;
    if (fused_gu && g_exp_phase != 2) {
        const dim3 gl((unsigned) (L.n_ff / 32), (unsigned) cap_groups);
        const size_t sh = (size_t) lds_nt * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
        switch (L.gu_type) {
            case 8:  native_gu_fused_kernel<8><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 10: native_gu_fused_kernel<10><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 11: native_gu_fused_kernel<11><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 12: native_gu_fused_kernel<12><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 13: native_gu_fused_kernel<13><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: native_gu_fused_kernel<14><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
#endif
            case 16: launch_gu_fused_iq<16>(gl, sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 17: launch_gu_fused_iq<17>(gl, sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 18: launch_gu_fused_iq3xxs(gl, sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 20: native_gu_fused_kernel<20><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 21: launch_gu_fused_iq<21>(gl, sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 23: native_gu_fused_kernel<23><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 29: native_gu_fused_kernel<29><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 40: native_gu_fused_kernel<40><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            case 42: native_gu_fused_kernel<42><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
            default: launch_gu_fused_iq<22>(gl, sh, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, hq, lds_nt, g_qwen4_subwarp); break;
        }
        check("native_expert_grouped/gu fused");
    }
#endif
    // 147-verify STRATA_GU_SWIGLU=1: gate/up + SwiGLU + q8_1 in one launch where the CUDA layout's 16-lane kernel would run
    bool gs_done = false;
#if STRATA_EXP_LAYOUTS
    const bool gs_layout = !fused_gu && (em0 == 0 || (em0 >= 5 && kExpFallback == 0));
#else
    const bool gs_layout = true;
#endif
    if (gs_layout && !nib_layout(L) && g_exp_phase == 0 && !v1 && gu_swiglu_on() && !(expdec_mode() && !g_old_kernels && expdec_gu_ok(L))) {
        switch (L.gu_type) {
#define STRATA_GS(T) case T: gs_done = launch_gu_swiglu<T>(L, gy, s, grp_ptr, grp_start, n_groups, ent_tok, X, hq); break;
            STRATA_GU_FMTS(STRATA_GS)
#undef STRATA_GS
            default: break;
        }
        if (gs_done) check("native_expert_grouped/gu+swiglu");
    }
    {   // BW-MEASURE: which gate/up form ran: 1 = fused gate/up/SwiGLU/q8_1 (em 8), 2 = GU_SWIGLU one launch, 3 = separate gate/up + SwiGLU launches
#if STRATA_EXP_LAYOUTS
        const int gu_form = fused_gu ? 1 : (gs_done ? 2 : 3);
#else
        const int gu_form = gs_done ? 2 : 3;
#endif
        strata::dispatch::kernel(strata::dispatch::kExpert, gu_form, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
    }
#if STRATA_EXP_LAYOUTS
    const bool run_gu_sep = (g_exp_phase != 2 && !fused_gu && !gs_done);
#else
    const bool run_gu_sep = (g_exp_phase != 2 && !gs_done);
#endif
    if (run_gu_sep) {
#if STRATA_EXP_LAYOUTS
    const bool lds_gu = !nib_layout(L) && (em0 == 5 || em0 == 6 || em0 == 7 || em0 == 8) && ((kExpLds16 && L.gu_type == 16) || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23);
    if (lds_gu) {
        const dim3 gl((unsigned) ((2 * L.n_ff + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const int gu_lowvgpr = env_int_or("STRATA_GU_LDS_LOWVGPR", 2);
        if (em0 >= 7 && gu_lowvgpr >= 1 && cap_entries <= 8) {
            const size_t sh1 = (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
            switch (L.gu_type) {
                case 16: native_gu_lds_n1_kernel<16, 1><<<gl, 256, sh1, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 18: native_gu_lds_n1_kernel<18, 1><<<gl, 256, sh1, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 21: native_gu_lds_n1_kernel<21, 1><<<gl, 256, sh1, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 23: native_gu_lds_n1_kernel<23, 1><<<gl, 256, sh1, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: native_gu_lds_n1_kernel<22, 1><<<gl, 256, sh1, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
        } else if (em0 >= 7 && gu_lowvgpr >= 2) {
            const size_t sh2 = 2u * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
            switch (L.gu_type) {
                case 16: native_gu_lds_n2_kernel<16, 1><<<gl, 256, sh2, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 18: native_gu_lds_n2_kernel<18, 1><<<gl, 256, sh2, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 21: native_gu_lds_n2_kernel<21, 1><<<gl, 256, sh2, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 23: native_gu_lds_n2_kernel<23, 1><<<gl, 256, sh2, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: native_gu_lds_n2_kernel<22, 1><<<gl, 256, sh2, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
        } else {
            const size_t sh = (size_t) LDS_NT * (size_t) (L.n_embd / 32) * sizeof(block_q8_1);
            switch (L.gu_type) {
                case 16: if (em0 >= 7) native_gu_lds_kernel<16, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<16, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<16, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 18: if (em0 >= 7) native_gu_lds_kernel<18, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<18, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<18, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 21: if (em0 >= 7) native_gu_lds_kernel<21, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<21, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<21, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                case 23: if (em0 >= 7) native_gu_lds_kernel<23, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<23, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
                default: if (em0 >= 7) native_gu_lds_kernel<22, 1, true><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else if (em0 == 6) native_gu_lds_kernel<22, 1><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); else native_gu_lds_kernel<22, 0><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
            }
        }
    } else {
    const int em = em0 >= 5 ? kExpFallback : em0;
    const dim3 ggu_amd((unsigned) ((2 * L.n_ff + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_GU_AMD(T) \
    case T: if (em == 1) native_gu_amd_kernel<T, 1><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else if (em == 4) native_gu_amd_kernel<T, 4><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); \
            else native_gu_amd_kernel<T, 2><<<ggu_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
    // the AMD layouts cover the IQ packs' gate/up types; Unsloth's Q4_K / Q5_K take the CUDA layout below
    const bool amd_gu = L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 ||
                        L.gu_type == 23 || L.gu_type == 29 || L.gu_type == 42;
    if ((em == 1 || em == 2 || em == 4) && amd_gu && !nib_layout(L)) {
        switch (L.gu_type) {
            STRATA_GU_AMD(16) STRATA_GU_AMD(17) STRATA_GU_AMD(18) STRATA_GU_AMD(21) STRATA_GU_AMD(22) STRATA_GU_AMD(23)
            STRATA_GU_AMD(29) STRATA_GU_AMD(42)
        }
    } else
#undef STRATA_GU_AMD
#endif
#if STRATA_NIBBLE_KERNELS_BUILT
    if (nib_layout(L))   // STRATA_EXPERT_NIBBLE: a converted layer's VRAM slots, native_gu_multi_kernel's grid and bits
        launch_gu_nib(L, dim3((unsigned) (strata::core::nibble::kRows / 16), (unsigned) gy), s, grp_ptr, grp_start,
                      n_groups, ent_tok, X, gate, up);
    else
#endif
    if (!expdec_gu(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_tok, X, gate, up))   // STRATA_EXPDEC=1
    switch (L.gu_type) {
#define STRATA_GU(T) case T: launch_gu<T>(ggu, s, grp_ptr, grp_start, n_groups, ent_tok, X, L, gate, up); break;
        STRATA_GU_FMTS(STRATA_GU)
#undef STRATA_GU
        default: std::fprintf(stderr, "native_expert_grouped: gate/up type %d\n", L.gu_type); std::exit(1);
    }
#if STRATA_EXP_LAYOUTS
    }
#endif
    check("native_expert_grouped/gu");
    if (g_exp_phase == 3) return;   // the bench: gate/up only
    const long long nh = (long long) cap_entries * L.n_ff;
    const bool sw_v1 = v1;
    // APR: Hadamard-folded down weights take the rotated h, so h exists as floats first (the separate passes)
    if (sw_v1 || L.had_block > 0) {
        swiglu_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, h, nh);
        if (L.had_block > 0)   // APR: the down weights are Hadamard-folded, so is their input (in place, every entry row)
            hadamard_rows(h, h, cap_entries, L.n_ff, L.had_block, L.d_signs, s);
        quantize_q8_1_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(h, hq, nh);
    } else {
        swiglu_q8_1_entries_kernel<<<(unsigned) ((nh + 255) / 256), 256, 0, s>>>(gate, up, grp_start, n_groups,
                                                                                (int) L.n_ff, hq);
    }
    check("native_expert_grouped/swiglu");
    }
    if (g_exp_phase == 1) return;
    const bool tq_sub8 = (L.d_type == 144 || L.d_type == 146) && !g_old_kernels && !g_no_sub16_gu && L.n_ff == 640 && (tq_stage_on() || tq_sub8_on());   // the trellis down rows as 8-lane rows
    const bool d_sub8_16 = g_qwen4_subwarp && !g_old_kernels && !g_no_sub16_gu && L.n_ff == 512 && d_split(L.d_type) &&
                           d_calls(L.d_type, L.n_ff) == 16;
    const int d_rows = d_sub8_16 ? 32 :
                       (!g_old_kernels && !g_no_sub16_gu && L.n_ff == 640) ? (L.d_type == 20 || L.d_type == 40 || tq_sub8 ? 32 : (L.d_type == 42 ? 16 : 8)) : 8;
    const int tq_ch = tq_sub8 ? tq_row_chunks() : 1;   // the staged trellis down kernel takes this many 32-row chunks a block
    const dim3 gd((unsigned) (((L.n_embd + d_rows - 1) / d_rows + tq_ch - 1) / tq_ch), (unsigned) gy);
#if STRATA_DOWN_WS_BUILT
    if (down_ws_on(L)) {   // STRATA_DOWN_WS=1 (cc 6.0): the staged down rows, bitwise native_down_multi_kernel's
        launch_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out);
        check("native_expert_grouped/down ws");
        return;
    }
#endif
    if (sm86_down_ws(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out)) {
        check("native_expert_grouped/down sm86_ws");
        return;
    }
#if STRATA_EXP_LAYOUTS
    const int em0d = sm75_down_em(em0, cap_groups);
    // RX 7800 XT (gfx1101) takes native_down_lds_kernel<20> directly without per-call gfx1151 device checks.
    const bool lds_down_ok = L.n_ff <= 4096 &&
                             (L.d_type == 8 || L.d_type == 12 || L.d_type == 13 ||
#ifdef STRATA_Q6K_EXPERTS
                              L.d_type == 14 ||
#endif
                              L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 20 || L.d_type == 21 || L.d_type == 22 || L.d_type == 23 ||
                              L.d_type == 42 || L.d_type == 40);
    if ((em0d == 7 || em0d == 8) && lds_down_ok) {
        const dim3 gl((unsigned) ((L.n_embd + LDS_RB - 1) / LDS_RB), (unsigned) cap_groups);
        const size_t sh = (size_t) lds_nt * (size_t) (L.n_ff / 32) * sizeof(block_q8_1);
        const bool use_n16_split = down_lds_n16_runtime();
        if (use_n16_split && L.n_ff == 512 && !g_qwen4_subwarp &&
            (L.d_type == 16 || L.d_type == 17 || L.d_type == 18 || L.d_type == 21 || L.d_type == 22)) {
            switch (L.d_type) {
                case 16: native_down_lds_n16_kernel<16><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt); break;
                case 17: native_down_lds_n16_kernel<17><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt); break;
                case 18: native_down_lds_n16_kernel<18><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt); break;
                case 21: native_down_lds_n16_kernel<21><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt); break;
                case 22: native_down_lds_n16_kernel<22><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt); break;
                default: break;
            }
            check("native_expert_grouped/down_n16");
            return;
        }
        switch (L.d_type) {
            case 8:  native_down_lds_kernel<8><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 12: native_down_lds_kernel<12><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 13: native_down_lds_kernel<13><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
#ifdef STRATA_Q6K_EXPERTS
            case 14: native_down_lds_kernel<14><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
#endif
            case 16: native_down_lds_kernel<16><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 17: native_down_lds_kernel<17><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 18: launch_down_lds_iq3xxs(gl, sh, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 20: native_down_lds_kernel<20><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 21: native_down_lds_kernel<21><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 22: native_down_lds_kernel<22><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 23: native_down_lds_kernel<23><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            case 40: native_down_lds_kernel<40><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
            default: native_down_lds_kernel<42><<<gl, 256, sh, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out, lds_nt, g_qwen4_subwarp); break;
        }
        check("native_expert_grouped/down");
        return;
    }
    const int em = em0d >= 5 ? kExpFallback : em0d;
    const dim3 gd_amd((unsigned) ((L.n_embd + (em == 1 ? 3 : em == 4 ? 31 : 15)) / (em == 1 ? 4 : em == 4 ? 32 : 16)), (unsigned) cap_groups);
#define STRATA_D_AMD(T) \
    case T: if (em == 1) native_down_amd_kernel<T, 1><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else if (em == 4) native_down_amd_kernel<T, 4><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); \
            else native_down_amd_kernel<T, 2><<<gd_amd, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
    // the AMD layouts cover the IQ packs' down types; the others (Unsloth's Q4_K / Q5_K / Q5_1 / Q8_0) take the
    // CUDA layout below
    if ((em == 1 || em == 2 || em == 4) && (L.d_type == 20 || L.d_type == 23 || L.d_type == 42)) {
        switch (L.d_type) {
            STRATA_D_AMD(20) STRATA_D_AMD(23) STRATA_D_AMD(42)
        }
    } else
#undef STRATA_D_AMD
#endif
    if (!expdec_down(L, gy, cap_groups, s, grp_ptr, grp_start, n_groups, ent_dst, hq, out))   // STRATA_EXPDEC=1
    switch (L.d_type) {
#define STRATA_DOWN(T) case T: launch_down<T>(gd, s, grp_ptr, grp_start, n_groups, ent_dst, hq, L, out); break;
        STRATA_D_FMTS(STRATA_DOWN)
#undef STRATA_DOWN
        default: std::fprintf(stderr, "native_expert_grouped: down type %d\n", L.d_type); std::exit(1);
    }
    check("native_expert_grouped/down");
}

}  // namespace strata::kernels

#include "iq_kernels_wmma_nibble_api.cuh"
