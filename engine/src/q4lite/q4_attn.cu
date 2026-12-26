#include "../common/device_math.cuh"
// src/q4lite/q4_attn.cu - see q4_attn.hpp.  The heavy kernels (norm + rope, indexer pooling / scores / top-k, attention) are Flash-Next's, compiled at the q4_lite
// geometry; this file wires them to the HF semantics of Qwen4 (gammas 1 + w, selection width 512 groups + tail, projection layouts) and adds the small
// glue kernels (index_qk split, batched fp16 KV append, rope position fill).  Plain CUDA, no tensor-core or PTX code of its own.
#include "q4_attn.hpp"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "swift_w7_q4lite_callsite_bridge_gfx1101.hpp"
#endif
#if defined(STRATA_USE_HIP)
#include "../kernels/hip/gfx1101_kv_k5v4_hadamard.cuh"
#endif
#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/gfx1101_cuh_kv_k5v4_dp4a_bridge.hpp"
#endif
#include "q4_env.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

#include "strata/core/geometry.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/rope_scaling.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::q4lite {
namespace K = strata::kernels;
namespace {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q4_attn.cu requires RDNA3 Wave32");
#endif

inline cudaError_t attn_sync_stream(cudaStream_t st) {
    const cudaError_t q = cudaStreamQuery(st);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(st);
}

constexpr float kEps = 1e-6f;
constexpr int kTail = 3;   // ixb - 1

inline int kv_sink_env_tokens() {
    static std::atomic<int> cache{-1};
    int c = cache.load(std::memory_order_relaxed);
    if (c >= 0) return c;
    const int n = env_int("STRATA_KV_SINK", 0);
    c = (n == 1 ? 4 : (n >= 2 && n <= 16 ? n : 0));
    cache.store(c, std::memory_order_relaxed);
    return c;
}

inline size_t al16(size_t x) { return (x + 15) & ~size_t(15); }
inline bool is_aligned16(const void* p) { return ::strata::src_common::is_aligned16(p); }
inline bool is_aligned8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }

#if defined(__HIP_PLATFORM_AMD__)
inline bool k5v4_flash_decode_sink_eligible(const AttnShape& s, const AttnState& st, int nb) noexcept {
    namespace bridge_b = strata::kernels::gfx1101_bridge_b;
    constexpr auto kContract = bridge_b::get_contract();
    static_assert(kContract.wave_size == 32, "k5v4 bridge requires Wave32");
    static_assert(kContract.scratch_bytes == 0u, "k5v4 bridge requires SCR = 0 B");
    static_assert(kContract.kv_fp8 == 0, "k5v4 bridge requires STRATA_KV_FP8 = 0");
    static_assert(kContract.sink_tokens == 16, "k5v4 bridge expects Sink-16 window");
    const int n_sink = st.kv_sink_tokens > 0 ? st.kv_sink_tokens : kv_sink_env_tokens();
    const bool sink_ok = (n_sink == 0) || (n_sink <= kContract.sink_tokens);
    return st.kv_fmt == kKvK5V4 && st.k_k5 != nullptr && st.v_k4 != nullptr &&
           nb >= 1 && s.hd == 256 && s.nkv > 0 && sink_ok &&
           bridge_b::flash_k5v4::flash_decode_persistent_scratch_bytes() == 0u;
}
#endif

float* g_cos = nullptr;
float* g_sin = nullptr;

bool shape_ok(const AttnShape& s, std::string& err) {
    const auto& g = strata::core::kCompiledGeometry;
    if (s.nh != g.n_head || s.nkv != g.n_head_kv || s.hd != g.head_dim || s.n_rot != g.n_rot || s.ixh != g.idx_q_heads || s.ixd != g.idx_key_dim ||
        s.ixb != g.idx_block || s.ix_budget != g.idx_top_k) {
        err = "attn: the shape differs from the compiled geometry (core/geometry.hpp)";
        return false;
    }
    return true;
}
bool launch_ok(std::string& err, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return false;
}

K::QsaShapes qshapes(const AttnShape& s) {
    K::QsaShapes q = K::qsa_real_shapes();   // page_size 4
    q.n_head = s.nh; q.n_head_kv = s.nkv; q.head_dim = s.hd; q.n_rot = s.n_rot;
    q.idx_n_head = s.ixh; q.idx_dim = s.ixd; q.idx_block = s.ixb; q.idx_top_k = s.ix_budget;
    return q;
}

__device__ __forceinline__ int div_pos_fast(int num, int den) {
    if (den <= 0) return 0;
    return ((den & (den - 1)) == 0) ? (num >> (__ffs(den) - 1)) : (num / den);
}

inline int pow2_shift(int v) {
    int s = 0;
    while ((v >> s) > 1) ++s;
    return s;
}

// identity page table init on device (avoids host std::vector allocation + synchronous H2D copy)
__global__ void __launch_bounds__(256, 4) init_page_table_kernel(int32_t* __restrict__ tab, int pages) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < pages) tab[i] = i;
}

__global__ void __launch_bounds__(256, 4) init_page_table_vec4_kernel(int32_t* __restrict__ tab, int pages4) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= pages4) return;
    const int b = i4 << 2;
    reinterpret_cast<int4*>(tab)[i4] = make_int4(b, b + 1, b + 2, b + 3);
}

// positions of the rows of a [N][per] row-major block: pos0 + row / per
__global__ void __launch_bounds__(256, 4) fill_pos_kernel(int32_t* pos, int rows, int per, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i / per;
}

__global__ void __launch_bounds__(256, 4) fill_pos_pow2_kernel(int32_t* __restrict__ pos, int rows, int per_shift, int pos0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + (i >> per_shift);
}

__global__ void __launch_bounds__(256, 4) fill_pos_pow2_vec4_kernel(int32_t* __restrict__ pos, int rows4, int shift_m2, int pos0) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= rows4) return;
    const int v = pos0 + (i4 >> shift_m2);
    reinterpret_cast<int4*>(pos)[i4] = make_int4(v, v, v, v);
}

inline void launch_fill_pos(int32_t* pos, int rows, int per, int pos0, cudaStream_t st) {
    if (!pos || rows <= 0 || per <= 0) return;
    if ((per & (per - 1)) == 0) {
        const int sh = pow2_shift(per);
        if (per >= 4 && (rows & 3) == 0 && is_aligned16(pos)) {
            const int rows4 = rows >> 2;
            const int blk = rows4 <= 32 ? 32 : (rows4 <= 128 ? 128 : 256);
            fill_pos_pow2_vec4_kernel<<<(rows4 + blk - 1) / blk, blk, 0, st>>>(pos, rows4, sh - 2, pos0);
            return;
        }
        const int blk = rows <= 32 ? 32 : (rows <= 128 ? 128 : 256);
        fill_pos_pow2_kernel<<<(rows + blk - 1) / blk, blk, 0, st>>>(pos, rows, sh, pos0);
        return;
    }
    const int blk = rows <= 32 ? 32 : (rows <= 128 ? 128 : 256);
    fill_pos_kernel<<<(rows + blk - 1) / blk, blk, 0, st>>>(pos, rows, per, pos0);
}

// index_qk_proj [N][(ixh+1)*ixd] -> qi [N][ixh*ixd] and raw [N][ixd]
__global__ void __launch_bounds__(256, 4) split_idx_kernel(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw, int N, int qw, int kw) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t row_w = (size_t) (qw + kw);
    if (i >= (size_t) N * row_w) return;
    const size_t t = i / row_w;
    const int c = (int) (i - t * row_w);
    const float v = idx[i];
    if (c < qw) qi[t * qw + c] = v; else raw[t * kw + (c - qw)] = v;
}

// 128-bit float4 vectorized split_idx (zero 64-bit integer division, 4x fewer memory transactions; bit-exact copy).
__global__ void __launch_bounds__(128, 4) split_idx_vec4_kernel(const float* __restrict__ idx, float* __restrict__ qi, float* __restrict__ raw, int N, int qw4, int kw4) {
    const int row_w4 = qw4 + kw4;
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (c4 >= row_w4) return;
    const float4* __restrict__ idx4 = reinterpret_cast<const float4*>(idx);
    float4* __restrict__ qi4 = reinterpret_cast<float4*>(qi);
    float4* __restrict__ raw4 = reinterpret_cast<float4*>(raw);
    for (int t = blockIdx.y; t < N; t += gridDim.y) {
        const float4 v = idx4[(size_t) t * row_w4 + c4];
        if (c4 < qw4) qi4[(size_t) t * qw4 + c4] = v;
        else raw4[(size_t) t * kw4 + (c4 - qw4)] = v;
    }
}

inline void launch_split_idx(const float* idx, float* qi, float* raw, int N, int qw, int kw, cudaStream_t st) {
    if (!idx || !qi || !raw || N <= 0 || qw < 0 || kw < 0 || (qw + kw) <= 0) return;
    if (((qw | kw) & 3) == 0 && is_aligned16(idx) && is_aligned16(qi) && is_aligned16(raw)) {
        const int qw4 = qw >> 2, kw4 = kw >> 2;
        const int row_w4 = qw4 + kw4;
        const int blk = ((qw4 & 31) == 0 && (kw4 & 31) == 0) ? 32 : 128;
        const int gx = (row_w4 + blk - 1) / blk;
        const int gy = N < 65535 ? N : 65535;
        split_idx_vec4_kernel<<<dim3((unsigned) gx, (unsigned) gy), (unsigned) blk, 0, st>>>(idx, qi, raw, N, qw4, kw4);
        return;
    }
    split_idx_kernel<<<(unsigned) (((size_t) N * (qw + kw) + 255) / 256), 256, 0, st>>>(idx, qi, raw, N, qw, kw);
}

// fp16 KV append of N cells at pos0..: pool layout [page][kv_head][4][hd], identity page table
__global__ void __launch_bounds__(256, 4) kv_append_batch_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int N,
                                       int pos0, int nkv, int hd) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nkv_hd = (size_t) nkv * hd;
    if (i >= (size_t) N * nkv_hd) return;
    const size_t t = i / nkv_hd;
    const int r = (int) (i - t * nkv_hd);
    const int h = r / hd, d = r - h * hd;
    const size_t cell = (size_t) pos0 + t;
    const size_t row = ((cell >> 2) * nkv + h) * 4 + (cell & 3);
    kp[row * hd + d] = K::f16_from_f32(k[i]);
    vp[row * hd + d] = K::f16_from_f32(v[i]);
}

// Vectorized float4 -> ushort4 FP16 KV append (zero division, block-uniform cell/row in SGPRs, 128B MALL-aligned coalesced stores; bit-exact f16_from_f32).
__global__ void __launch_bounds__(256, 4) kv_append_batch_vec4_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v,
                                                                      int N, int pos0, int nkv, int hd4) {
    const int h = blockIdx.x;
    const int d4 = threadIdx.x;
    if (d4 >= hd4) return;
    const float4* __restrict__ k4 = reinterpret_cast<const float4*>(k);
    const float4* __restrict__ v4 = reinterpret_cast<const float4*>(v);
    ushort4* __restrict__ kp4 = reinterpret_cast<ushort4*>(kp);
    ushort4* __restrict__ vp4 = reinterpret_cast<ushort4*>(vp);
    for (int t = blockIdx.y; t < N; t += gridDim.y) {
        const size_t src = ((size_t) t * nkv + h) * hd4 + d4;
        const float4 kv = k4[src];
        const float4 vv = v4[src];
        const size_t cell = (size_t) pos0 + t;
        const size_t dst = (((cell >> 2) * nkv + h) * 4 + (cell & 3)) * hd4 + d4;
        kp4[dst] = make_ushort4(K::f16_from_f32(kv.x), K::f16_from_f32(kv.y), K::f16_from_f32(kv.z), K::f16_from_f32(kv.w));
        vp4[dst] = make_ushort4(K::f16_from_f32(vv.x), K::f16_from_f32(vv.y), K::f16_from_f32(vv.z), K::f16_from_f32(vv.w));
    }
}

inline void launch_kv_append_batch(uint16_t* kp, uint16_t* vp, const float* k, const float* v, int N, int pos0, int nkv, int hd, cudaStream_t st) {
    if (!kp || !vp || !k || !v || N <= 0 || nkv <= 0 || hd <= 0) return;
    if ((hd & 3) == 0 && hd <= 1024 && is_aligned16(k) && is_aligned16(v) && is_aligned8(kp) && is_aligned8(vp)) {
        const int hd4 = hd >> 2;
        const int gy = N < 65535 ? N : 65535;
        kv_append_batch_vec4_kernel<<<dim3((unsigned) nkv, (unsigned) gy), (unsigned) hd4, 0, st>>>(kp, vp, k, v, N, pos0, nkv, hd4);
        return;
    }
    kv_append_batch_kernel<<<(unsigned) (((size_t) N * nkv * hd + 255) / 256), 256, 0, st>>>(kp, vp, k, v, N, pos0, nkv, hd);
}

__global__ void __launch_bounds__(128, 4) gamma_kernel(const float* __restrict__ w, float* __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = 1.0f + w[i];
}

__global__ void __launch_bounds__(128, 4) gamma_vec4_kernel(const float* __restrict__ w, float* __restrict__ out, int n4) {
    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(w)[i4];
    reinterpret_cast<float4*>(out)[i4] = make_float4(1.0f + v.x, 1.0f + v.y, 1.0f + v.z, 1.0f + v.w);
}

// step records {pos, n_kv, n_bid, width} of N queries, written on the device (no host copy: nothing synchronises the stream).
// HF width: 512 complete groups + the unfinished group's tokens (NOT the GGUF engine's min(n_kv, budget + r - 1) cells).
__global__ void __launch_bounds__(128, 4) steps_kernel(int32_t* steps, int N, int pos0, int budget, int ixb) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N) return;
    const int n_kv = pos0 + t + 1;
    int32_t* r = steps + (size_t) t * K::kStepCount;
    r[K::kStepPos] = pos0 + t;
    r[K::kStepNKv] = n_kv;
    const int n_bid = div_pos_fast(n_kv, ixb);
    r[K::kStepNBid] = n_bid;
    r[K::kStepWidth] = min(n_kv, budget + (n_kv - n_bid * ixb));
}
void upload_steps(const AttnShape& s, AttnScratch& sc, int N, int pos0, cudaStream_t st) {
    if (!sc.steps || N <= 0 || s.ixb <= 0) return;
    const int blk = N <= 32 ? 32 : 128;
    steps_kernel<<<(N + blk - 1) / blk, blk, 0, st>>>(sc.steps, N, pos0, s.ix_budget, s.ixb);
}

// native_qsa_rms_norm_rope launches one block per row and refuses more than 65535 rows: long prefill chunks (N * 16 query rows) go in slices
void norm_rope_rows(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot, float eps, const K::RopeScaling& sc, const int32_t* pos,
                    cudaStream_t stream) {
    if (!x || !gamma || !out || !pos || rows <= 0 || head_dim <= 0) return;
    constexpr int kMaxRows = 65535;
    for (int r0 = 0; r0 < rows; r0 += kMaxRows) {
        const int nr = std::min(kMaxRows, rows - r0);
        K::native_qsa_rms_norm_rope(x + (size_t) r0 * in_stride, in_stride, gamma, out + (size_t) r0 * head_dim, nr, head_dim, n_rot, eps, sc, pos + r0, stream);
    }
}

K::QsaAttnPools pools_of(const AttnState& st) {
    K::QsaAttnPools p;
    p.k_pool = st.k_pool;
    p.v_pool = st.v_pool;
    p.page_table = st.page_table;
    if (st.kv_fmt != kKvFp16) {   // --kv int8 | fp8 | k8v4 (p.fp8 took the process-wide switch when p was built)
        p.k_q = st.k_q;
        p.v_q = st.v_q;
        p.k_scale = st.k_scale;
        p.v_scale = st.v_scale;
        p.v_q4 = st.v_q4;
        p.k_q4 = st.k_q4;
    }
    return p;
}

int g_kv_fmt = kKvFp16;

// bytes of the K/V pools of `pages` pages (4 cells each) per format; fp16 is the 2 x al16 it always was
size_t kv_pool_bytes(const AttnShape& s, size_t pages, int fmt) {
    const size_t cells = pages * s.nkv * 4;
    if (fmt == kKvInt8 || fmt == kKvFp8) return 2 * al16(cells * s.hd) + 2 * al16(cells * (s.hd / 64) * 2);
    if (fmt == kKvQ4) return 2 * al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK8V4) return al16(cells * s.hd) + al16(cells * (s.hd / 64) * 2) + al16(cells * K::kv_q4_bytes_per_head(s.hd));
    if (fmt == kKvK5V4) {
#if defined(STRATA_USE_HIP)
        const size_t kb = (size_t) strata::kernels::hip_k5v4::k5v4_k_row_bytes(s.hd);
        const size_t vb = (size_t) strata::kernels::hip_k5v4::k5v4_v_row_bytes(s.hd);
        const int n_sink = kv_sink_env_tokens();
        const size_t sb = n_sink > 0 ? 2 * al16((size_t) strata::kernels::hip_k5v4::kv_sink_plane_bytes(s.nkv, s.hd, n_sink)) : 0;
        return al16(cells * kb) + al16(cells * vb) + sb;
#else
        return al16(cells * 168ULL) + al16(cells * 136ULL);
#endif
    }
    return 2 * al16(cells * s.hd * 2);
}

// KV append of N tokens whose step records (kStepCount ints each, position in kStepPos, on the device) are `steps`: N == 1 is the decode token (the *_step kernels), N > 1 a
// batch / speculative window (the *_steps kernels).  Quantized formats only (fp16 has its own append kernels at the call sites).
void kv_append_fmt(const AttnShape& s, const AttnState& st, AttnScratch& sc, const float* k, const float* v, int N, const int32_t* steps, cudaStream_t stream) {
    const K::QsaShapes q = qshapes(s);
    const bool one = N == 1;
    if (st.kv_fmt == kKvInt8 || st.kv_fmt == kKvFp8) {
        if (one) K::kv_append_q8_step(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, steps, k, v, q, stream);
        else K::kv_append_q8_steps(st.k_q, st.v_q, st.k_scale, st.v_scale, st.page_table, steps, K::kStepCount, k, v, s.kv_width(), N, q, stream, nullptr);
    } else if (st.kv_fmt == kKvQ4) {   // q4_0: K and V rotated (K in place in sc.k, V into sc.v_rot), the queries are rotated by the caller
        K::fwht256_cuda(k, sc.k, (int64_t) (one ? 1 : N) * s.nkv, stream);
        K::fwht256_cuda(v, sc.v_rot, (int64_t) (one ? 1 : N) * s.nkv, stream);
        if (one) K::kv_append_q4_step(st.k_q4, st.v_q4, st.page_table, steps, sc.k, sc.v_rot, q, stream);
        else K::kv_append_q4_steps(st.k_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.k, sc.v_rot, q, stream);
    } else {   // k8v4: int8 K (unrotated, so the scores stay exact; both halves of the call write K's array) + rotated q4_0 V
        if (one) {
            K::kv_append_q8_step(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, steps, k, k, q, stream);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) s.nkv, stream);
            K::kv_append_q4_step(st.v_q4, st.v_q4, st.page_table, steps, sc.v_rot, sc.v_rot, q, stream);
        } else {
            K::kv_append_q8_steps(st.k_q, st.k_q, st.k_scale, st.k_scale, st.page_table, steps, K::kStepCount, k, k, s.kv_width(), N, q, stream, nullptr);
            K::fwht256_cuda(v, sc.v_rot, (int64_t) N * s.nkv, stream);
            K::kv_append_q4_steps(st.v_q4, st.v_q4, st.page_table, steps, K::kStepCount, N, sc.v_rot, sc.v_rot, q, stream);
        }
    }
}

// Lock-free atomic env cache (refreshed at init/assign/reset; zero per-layer std::getenv, zero static-const caching).
constexpr uint32_t kAttnEnvInit = 1u << 0;
constexpr uint32_t kAttnEnvTailLegacy = 1u << 1;
constexpr uint32_t kAttnEnvRawLegacy = 1u << 2;
std::atomic<uint32_t> g_attn_env_bits{0u};

void attn_refresh_env() {
    uint32_t bits = kAttnEnvInit;
    if (env_is_one("STRATA_Q4_ATTN_TAIL_LEGACY_COPY")) bits |= kAttnEnvTailLegacy;
    if (env_is_one("STRATA_Q4_ATTN_RAW_LEGACY_COPY")) bits |= kAttnEnvRawLegacy;
    g_attn_env_bits.store(bits, std::memory_order_relaxed);
}

inline uint32_t attn_env_bits() {
    uint32_t bits = g_attn_env_bits.load(std::memory_order_relaxed);
    if ((bits & kAttnEnvInit) == 0u) {
        attn_refresh_env();
        bits = g_attn_env_bits.load(std::memory_order_relaxed);
    }
    return bits;
}

inline bool attn_tail_legacy_copy_enabled() { return (attn_env_bits() & kAttnEnvTailLegacy) != 0u; }
inline bool attn_raw_legacy_copy_enabled() { return (attn_env_bits() & kAttnEnvRawLegacy) != 0u; }

bool assign_indexer_state(const AttnShape& s, size_t pages, uint8_t* p, AttnState& o, cudaStream_t stream = nullptr) {
    if (!p || pages == 0) return false;
    o.page_table = (int32_t*) p; p += al16(pages * 4);
    o.ix_tail = (float*) p;      p += al16((size_t) kTail * s.ixd * 4);
    o.ix_dead = (float*) p;      p += al16((size_t) s.ixd * 4);
    o.ix_pooled = (float*) p;    p += al16((pages + 1) * s.ixd * 4);
    o.ix_block_pos = (int32_t*) p;
    const int np = static_cast<int>(pages);
    if ((np & 3) == 0 && is_aligned16(o.page_table)) {
        const int np4 = np >> 2;
        init_page_table_vec4_kernel<<<(np4 + 255) / 256, 256, 0, stream>>>(o.page_table, np4);
    } else {
        init_page_table_kernel<<<(np + 255) / 256, 256, 0, stream>>>(o.page_table, np);
    }
    return cudaGetLastError() == cudaSuccess;
}

// the indexer append of N raw keys at p0 (steps already uploaded for these positions when !native)
void indexer_append(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* raw, int N, int p0, const AttnOptions& opt,
                    cudaStream_t stream, float* tail_override = nullptr) {
    const K::QsaShapes q = qshapes(s);
    const K::QsaIndexerBuffers ib{tail_override ? tail_override : st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
    if (opt.ix_native) {
        K::native_qsa_indexer_append_batch(raw, N, p0, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } else {
        upload_steps(s, sc, N, p0, stream);
        for (int t = 0; t < N; ++t)
            K::indexer_key_append(raw + (size_t) t * s.ixd, sc.steps + (size_t) t * K::kStepCount + K::kStepPos, 0, w.ixk_g, kEps, ib, q, g_cos, g_sin, stream);
    }
}

}  // namespace

bool attn_set_kv_format(int fmt) {
    if (fmt < kKvFp16 || fmt > kKvK5V4 || (fmt == kKvFp8 && !K::kKvFp8Built)) return false;
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    if (fmt == kKvFp8) return false;
#else
    if (fmt == kKvFp8 && !env_default_on("STRATA_KV_FP8")) return false;
#endif
    g_kv_fmt = fmt;
    K::kv_set_fp8(fmt == kKvFp8);
    return true;
}
int attn_kv_format() { return g_kv_fmt; }
bool attn_parse_kv_format(const char* name, int& fmt) {
    if (!name) return false;
    if (std::strcmp(name, "fp16") == 0) fmt = kKvFp16;
    else if (std::strcmp(name, "int8") == 0) fmt = kKvInt8;
    else if (std::strcmp(name, "fp8") == 0) fmt = kKvFp8;
    else if (std::strcmp(name, "k8v4") == 0) fmt = kKvK8V4;
    else if (std::strcmp(name, "q4_0") == 0 || std::strcmp(name, "q4") == 0) fmt = kKvQ4;
    else if (std::strcmp(name, "k5v4") == 0) fmt = kKvK5V4;
    else return false;
    return true;
}
const char* attn_kv_format_name(int fmt) { return fmt == kKvInt8 ? "int8" : fmt == kKvFp8 ? "fp8" : fmt == kKvK8V4 ? "k8v4" : fmt == kKvQ4 ? "q4_0" : fmt == kKvK5V4 ? "k5v4" : "fp16"; }
size_t attn_state_bytes(const AttnShape& s, int max_ctx) {
    if (max_ctx <= 0) return 0;
    const size_t pages = (size_t) max_ctx / 4;
    return kv_pool_bytes(s, pages, g_kv_fmt) + al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16;
}

bool attn_state_assign(const AttnShape& s, int max_ctx, void* base, AttnState& o) {
    if (!base || max_ctx % 4 != 0 || max_ctx < 8) return false;
    const size_t pages = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    {
        const size_t cells = pages * s.nkv * 4;
        if (g_kv_fmt == kKvFp16) {
            o.k_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
            o.v_pool = (uint16_t*) p; p += al16(cells * s.hd * 2);
        } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.v_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
        } else if (g_kv_fmt == kKvQ4) {
            o.k_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        } else if (g_kv_fmt == kKvK5V4) {
#if defined(STRATA_USE_HIP)
            const size_t kb = (size_t) strata::kernels::hip_k5v4::k5v4_k_row_bytes(s.hd);
            const size_t vb = (size_t) strata::kernels::hip_k5v4::k5v4_v_row_bytes(s.hd);
            o.k_k5 = p; p += al16(cells * kb);
            o.v_k4 = p; p += al16(cells * vb);
            const int n_sink = kv_sink_env_tokens();
            o.kv_sink_tokens = n_sink;
            if (o.kv_sink_tokens > 0) {
                const size_t sb = al16((size_t) strata::kernels::hip_k5v4::kv_sink_plane_bytes(s.nkv, s.hd, o.kv_sink_tokens));
                o.k_sink = (uint16_t*) p; p += sb;
                o.v_sink = (uint16_t*) p; p += sb;
            }
#else
            o.k_k5 = p; p += al16(cells * 168ULL);
            o.v_k4 = p; p += al16(cells * 136ULL);
#endif
        } else {
            o.k_q = (int8_t*) p;      p += al16(cells * s.hd);
            o.k_scale = (uint16_t*) p; p += al16(cells * (s.hd / 64) * 2);
            o.v_q4 = (uint8_t*) p;    p += al16(cells * K::kv_q4_bytes_per_head(s.hd));
        }
    }
    attn_refresh_env();
    return assign_indexer_state(s, pages, p, o);
}

// Q4-ELASTIC: the same state with the K and V pools given from outside (virtual ranges mapped as the context grows, q4_kv_elastic.hpp); the rest is carved from base
size_t attn_state_bytes_ext(const AttnShape& s, int max_ctx) {
    if (max_ctx <= 0) return 0;
    const size_t pages = (size_t) max_ctx / 4;
    return al16(pages * 4) + al16((size_t) kTail * s.ixd * 4) + al16((size_t) s.ixd * 4) + al16((pages + 1) * s.ixd * 4) + 16;
}

int attn_kv_pool_specs(const AttnShape& s, int max_ctx, KvPoolSpec out[4]) {
    if (!out || max_ctx <= 0 || s.nkv <= 0 || s.hd <= 0) return 0;
    const uint64_t pos = (uint64_t) max_ctx;
    const uint64_t nkv = (uint64_t) s.nkv, hd = (uint64_t) s.hd;
    auto put = [&](int i, uint64_t per_cell) { out[i].per_cell = per_cell; out[i].full = per_cell * pos; };
    const uint64_t scale = nkv * (hd / 64) * 2, q4 = nkv * (uint64_t) K::kv_q4_bytes_per_head(s.hd);
    if (g_kv_fmt == kKvFp16) { put(0, nkv * hd * 2); put(1, nkv * hd * 2); return 2; }
    if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) { put(0, nkv * hd); put(1, nkv * hd); put(2, scale); put(3, scale); return 4; }
    if (g_kv_fmt == kKvQ4) { put(0, q4); put(1, q4); return 2; }
    if (g_kv_fmt == kKvK5V4) {
#if defined(STRATA_USE_HIP)
        put(0, (uint64_t) s.nkv * (uint64_t) strata::kernels::hip_k5v4::k5v4_k_row_bytes(s.hd));
        put(1, (uint64_t) s.nkv * (uint64_t) strata::kernels::hip_k5v4::k5v4_v_row_bytes(s.hd));
#else
        put(0, (uint64_t) s.nkv * 168ULL);
        put(1, (uint64_t) s.nkv * 136ULL);
#endif
        return 2;
    }
    put(0, nkv * hd); put(1, scale); put(2, q4); return 3;   // k8v4: K int8 + its scales, V q4_0
}

bool attn_state_assign_ext(const AttnShape& s, int max_ctx, void* base, uint8_t* const* pools, int n_pools, AttnState& o) {
    KvPoolSpec sp[4];
    if (!base || !pools || max_ctx % 4 != 0 || max_ctx < 8 || n_pools != attn_kv_pool_specs(s, max_ctx, sp)) return false;
    const size_t pg = (size_t) max_ctx / 4;
    uint8_t* p = (uint8_t*) base;
    o.max_ctx = max_ctx;
    o.kv_fmt = g_kv_fmt;
    if (g_kv_fmt == kKvFp16) {
        o.k_pool = (uint16_t*) pools[0]; o.v_pool = (uint16_t*) pools[1];
    } else if (g_kv_fmt == kKvInt8 || g_kv_fmt == kKvFp8) {
        o.k_q = (int8_t*) pools[0]; o.v_q = (int8_t*) pools[1]; o.k_scale = (uint16_t*) pools[2]; o.v_scale = (uint16_t*) pools[3];
    } else if (g_kv_fmt == kKvQ4) {
        o.k_q4 = pools[0]; o.v_q4 = pools[1];
    } else if (g_kv_fmt == kKvK5V4) {
        o.k_k5 = pools[0]; o.v_k4 = pools[1];
    } else {
        o.k_q = (int8_t*) pools[0]; o.k_scale = (uint16_t*) pools[1]; o.v_q4 = pools[2];
    }
    attn_refresh_env();
    return assign_indexer_state(s, pg, p, o);
}

void attn_state_reset(const AttnShape& s, const AttnState& st, cudaStream_t stream) {
    attn_refresh_env();
    if (!st.ix_tail || !st.ix_dead || !st.ix_pooled || !st.ix_block_pos || st.max_ctx < 4) return;
    const size_t pages = (size_t) st.max_ctx / 4;
    const size_t tail_sz = al16((size_t) kTail * s.ixd * 4);
    const size_t dead_sz = al16((size_t) s.ixd * 4);
    const size_t pooled_sz = al16((pages + 1) * s.ixd * 4);
    const uint8_t* p0 = reinterpret_cast<const uint8_t*>(st.ix_tail);
    // Coalesce contiguous indexer state buffers into a single cudaMemsetAsync (saves 3 DMA launches/layer).
    if (reinterpret_cast<const uint8_t*>(st.ix_dead) == p0 + tail_sz &&
        reinterpret_cast<const uint8_t*>(st.ix_pooled) == p0 + tail_sz + dead_sz &&
        reinterpret_cast<const uint8_t*>(st.ix_block_pos) == p0 + tail_sz + dead_sz + pooled_sz) {
        cudaMemsetAsync(st.ix_tail, 0, tail_sz + dead_sz + pooled_sz + 4, stream);
        return;
    }
    cudaMemsetAsync(st.ix_tail, 0, (size_t) kTail * s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_dead, 0, (size_t) s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_pooled, 0, (size_t) (pages + 1) * (size_t) s.ixd * 4, stream);
    cudaMemsetAsync(st.ix_block_pos, 0, 4, stream);
    // the KV pools need no clearing: cells are read only after they are written
}

size_t attn_scratch_bytes(const AttnShape& s, int max_n, int max_ctx) {
    if (max_n <= 0 || max_ctx <= 0) return 0;
    const K::QsaShapes q = qshapes(s);
    const int cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    const int max_blocks = max_ctx / 4 + 2;
    const int sel_batch = std::min(256, max_n);
    const size_t attn_scr = (size_t) 32 * K::qsa_decode_attn_scratch_floats(cap, q) * 4;
    return 2 * al16((size_t) max_n * s.q_width() * 4) + al16((size_t) max_n * s.kv_width() * 4) + al16((size_t) max_n * s.ixh * s.ixd * 4) +
           al16((size_t) max_n * s.ixd * 4) + al16((size_t) max_n * s.nh * 4) + al16((size_t) max_n * K::kStepCount * 4) + al16((size_t) sel_batch * max_blocks * 4) +
           al16((size_t) max_n * cap * 4) + al16(attn_scr) + ((g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) ? al16((size_t) max_n * s.kv_width() * 4) : 0) + 64;
}

bool attn_scratch_assign(const AttnShape& s, int max_n, int max_ctx, void* base, AttnScratch& o) {
    if (!base || max_n <= 0 || max_ctx < 8) return false;
    const K::QsaShapes q = qshapes(s);
    o.max_n = max_n;
    o.cap = (int) K::qsa_selection_width(K::kTopkMaxCells, q);
    o.max_blocks = max_ctx / 4 + 2;
    o.sel_batch = std::min(256, max_n);
    o.attn_batch = 32;
    uint8_t* p = (uint8_t*) base;
    o.q = (float*) p;      p += al16((size_t) max_n * s.q_width() * 4);
    o.attn = (float*) p;   p += al16((size_t) max_n * s.q_width() * 4);
    o.k = (float*) p;      p += al16((size_t) max_n * s.kv_width() * 4);
    o.qi = (float*) p;     p += al16((size_t) max_n * s.ixh * s.ixd * 4);
    o.raw = (float*) p;    p += al16((size_t) max_n * s.ixd * 4);
    o.pos = (int32_t*) p;  p += al16((size_t) max_n * s.nh * 4);
    o.steps = (int32_t*) p; p += al16((size_t) max_n * K::kStepCount * 4);
    o.sel_scores = (float*) p; p += al16((size_t) o.sel_batch * o.max_blocks * 4);
    o.sel_ids = (int32_t*) p;  p += al16((size_t) max_n * o.cap * 4);
    o.attn_scratch = (float*) p;
    if (g_kv_fmt == kKvK8V4 || g_kv_fmt == kKvQ4) o.v_rot = (float*) (p + al16((size_t) 32 * K::qsa_decode_attn_scratch_floats(o.cap, q) * 4));
    return true;
}

void attn_gamma_1pw(const float* w, float* out, int n, cudaStream_t st) {
    if (!w || !out || n <= 0) return;
    if ((n & 3) == 0 && is_aligned16(w) && is_aligned16(out)) {
        const int n4 = n >> 2;
        const int blk = n4 <= 32 ? 32 : 128;
        gamma_vec4_kernel<<<(n4 + blk - 1) / blk, blk, 0, st>>>(w, out, n4);
        return;
    }
    gamma_kernel<<<(n + 127) / 128, 128, 0, st>>>(w, out, n);
}

bool attn_global_init(const AttnShape& s, int max_pos, std::string& err) {
    if (!shape_ok(s, err)) return false;
    attn_refresh_env();
#if defined(_WIN32)
    _putenv_s("STRATA_ROPE_TABLE", "1");
#else
    setenv("STRATA_ROPE_TABLE", "1", 1);
#endif
    // the decode attention variant with the lower latency at this geometry (attn_chunk_kernel_pre75 + merge v2, qsa_decode_attn.cu): 83 -> 55 us per layer at 4K on an A6000,
    // same results (tests); a user setting of STRATA_ATTN_DAILY (0 / 1) wins.  Read once at the first attention call.
    if (!env_set("STRATA_ATTN_DAILY")) {
#if defined(_WIN32)
        _putenv_s("STRATA_ATTN_DAILY", "1");
#else
        setenv("STRATA_ATTN_DAILY", "1", 1);
#endif
    }
    if (max_pos <= 0 || s.n_rot <= 0 || (s.n_rot & 1) != 0) {
        err = "attn_global_init: invalid max_pos or n_rot";
        return false;
    }
    if (g_cos) attn_global_release();
    const int pairs = s.n_rot / 2;
    std::vector<float> hc((size_t) max_pos * pairs), hs((size_t) max_pos * pairs);
    K::build_rope_table(s.n_rot, K::rope_scaling(), max_pos, hc.data(), hs.data());
    if (cudaMalloc((void**) &g_cos, hc.size() * 4) != cudaSuccess || cudaMalloc((void**) &g_sin, hs.size() * 4) != cudaSuccess) {
        (void) cudaGetLastError();
        attn_global_release();
        err = "attn_global_init: cudaMalloc failed";
        return false;
    }
    if (cudaMemcpyAsync(g_cos, hc.data(), hc.size() * 4, cudaMemcpyHostToDevice, 0) != cudaSuccess ||
        cudaMemcpyAsync(g_sin, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice, 0) != cudaSuccess ||
        attn_sync_stream(0) != cudaSuccess) {
        (void) cudaGetLastError();
        attn_global_release();
        err = "attn_global_init: cudaMemcpyAsync failed";
        return false;
    }
    K::rope_table_set(g_cos, g_sin, max_pos, K::rope_scaling());
    return true;
}

void attn_global_release() {
    if (g_cos) K::rope_table_release(g_cos);
    if (g_cos || g_sin) (void) cudaDeviceSynchronize();
    if (g_cos) cudaFree(g_cos);
    if (g_sin) cudaFree(g_sin);
    g_cos = g_sin = nullptr;
}

size_t attn_verify_bytes(const AttnShape& s) { return al16((size_t) kTail * s.ixd * 4) + al16((size_t) kAttnVerifyMax * s.ixd * 4); }
bool attn_verify_assign(const AttnShape& s, void* base, AttnVerifyBuf& o) {
    if (!base) return false;
    o.tail_save = (float*) base;
    o.raw = (float*) ((uint8_t*) base + al16((size_t) kTail * s.ixd * 4));
    o.n = 0;
    return true;
}

bool attn_run(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const float* q_proj, const float* k_proj, const float* v_proj,
              const float* idx_qk, int N, int pos0, float* out, cudaStream_t stream, std::string& err, const AttnOptions& opt, AttnVerifyBuf* vb) {
    if (!shape_ok(s, err)) return false;
    if (!q_proj || !k_proj || !v_proj || !idx_qk || !out) { err = "attn_run: null input/output buffer"; return false; }
    if (N < 1 || N > sc.max_n) { err = "attn_run: N out of range of the scratch"; return false; }
    if (pos0 < 0 || pos0 > st.max_ctx - N) { err = "attn_run: context exceeds max_ctx"; return false; }
    if (vb && (N > kAttnVerifyMax || !vb->tail_save || !vb->raw)) { err = "attn_run: invalid verify window"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        // 1. q / k norm + rope (q rows are the per-head [query | gate] rows of q_proj: stride 2*hd, the gate half is skipped), index split
        launch_fill_pos(sc.pos, N * s.nh, s.nh, pos0, stream);
        norm_rope_rows(q_proj, 2 * s.hd, w.q_g, sc.q, N * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        if ((N > 1 && s.nkv != s.nh) || (N == 1 && s.nkv > s.nh)) {
            launch_fill_pos(sc.pos, N * s.nkv, s.nkv, pos0, stream);
        }
        norm_rope_rows(k_proj, s.hd, w.k_g, sc.k, N * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        const bool raw_legacy_copy = attn_raw_legacy_copy_enabled();
        const bool direct_raw = (vb != nullptr) && !raw_legacy_copy;
        const bool zero_copy_n1 = (N == 1) && (vb == nullptr);
        const float* qi_in = zero_copy_n1 ? idx_qk : sc.qi;
        const float* raw_src = zero_copy_n1 ? (idx_qk + qw) : (direct_raw ? vb->raw : sc.raw);
        if (!zero_copy_n1) {
            launch_split_idx(idx_qk, sc.qi, direct_raw ? vb->raw : sc.raw, N, qw, s.ixd, stream);
        }
        if ((N > 1 && s.ixh != s.nkv) || (N == 1 && s.ixh > s.nh)) {
            launch_fill_pos(sc.pos, N * s.ixh, s.ixh, pos0, stream);
        }
        norm_rope_rows(qi_in, s.ixd, w.ixq_g, sc.qi, N * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), sc.pos, stream);
        // 2. KV append (build device step records once and reuse across kv_append_fmt, indexer, and selection)
        bool steps_uploaded = false;
        if (st.kv_fmt == kKvFp16) {
            launch_kv_append_batch(st.k_pool, st.v_pool, sc.k, v_proj, N, pos0, s.nkv, s.hd, stream);
        } else {
            upload_steps(s, sc, N, pos0, stream);
            steps_uploaded = true;
            kv_append_fmt(s, st, sc, sc.k, v_proj, N, sc.steps, stream);
        }
        // 3. indexer append (a window keeps what it needs to be undone; Wave 9 writes split_idx directly to vb->raw;
        //    Wave 11 runs verify append on vb->tail_save as scratch tail so st.ix_tail stays intact and rollback skips restore D2D)
        const bool tail_legacy_copy = attn_tail_legacy_copy_enabled();
        if (vb) {
            cudaMemcpyAsync(vb->tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            if (!direct_raw) {
                cudaMemcpyAsync(vb->raw, sc.raw, (size_t) N * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            }
            vb->n = N;
            vb->pos0 = pos0;
        }
        indexer_append(s, w, st, sc, raw_src, N, pos0, opt, stream, (vb && !tail_legacy_copy) ? vb->tail_save : nullptr);
        if (!opt.ix_native) steps_uploaded = true;
        // 4. selection: scores + top-k per query (HF widths in the step records; O(1) active count, no heap vector)
        if (!steps_uploaded) {
            upload_steps(s, sc, N, pos0, stream);
        }
        namespace w5 = strata::gfx1101::ext_wave5;
        for (int t0 = 0; t0 < N; t0 += sc.sel_batch) {
            const int nb = std::min(sc.sel_batch, N - t0);
            const int32_t* steps0 = sc.steps + (size_t) t0 * K::kStepCount;
            const int64_t active = (int64_t) ((pos0 + t0 + nb) / s.ixb) + 1;
            const float* qi0 = sc.qi + (size_t) t0 * qw;
#if defined(STRATA_USE_HIP)
            const bool use_score_wmma = opt.score_tc &&
                w5::rdna3_fa_prefer_wmma(s.ixd, nb, s.ixh, s.ixh > 1, /*has_mask=*/false);
#else
            const bool use_score_wmma = opt.score_tc;
#endif
            if (!(use_score_wmma && K::qsa_block_scores_tc(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active)))
                K::qsa_block_scores(st.ix_pooled, st.ix_dead, qi0, steps0, nb, sc.max_blocks, q, sc.sel_scores, stream, active);
            K::qsa_block_topk(sc.sel_scores, steps0, nb, sc.max_blocks, sc.cap, q, sc.sel_ids + (size_t) t0 * sc.cap, stream, active);
        }
        // 5. attention over the selected tokens
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) N * s.nh, stream);   // <Hq, Hk> = <q, k>
        const K::QsaAttnPools pools = pools_of(st);
        bool done = false;
#if defined(STRATA_USE_HIP)
        const int gqa_ratio = (s.nkv > 0) ? (s.nh / s.nkv) : 1;
        const bool gqa_opt = (s.nkv > 0 && s.nh > s.nkv);
        const bool use_prompt_wmma = opt.prompt_tc &&
            w5::rdna3_fa_prefer_wmma(s.hd, N, gqa_ratio, gqa_opt, /*has_mask=*/true);
#else
        const bool use_prompt_wmma = opt.prompt_tc && N >= 8;
#endif
        if (use_prompt_wmma)
            done = K::qsa_prompt_attn_batch(sc.q, pools, sc.sel_ids, sc.steps, sc.cap, q, sc.attn, N, stream);
        if (!done) {
            for (int t0 = 0; t0 < N; t0 += sc.attn_batch) {
                const int nb = std::min(sc.attn_batch, N - t0);
                // Removed dead k5v4_flash_decode_sink_eligible call.
                K::qsa_decode_attn_batch(sc.q + (size_t) t0 * s.q_width(), pools, sc.sel_ids + (size_t) t0 * sc.cap, sc.steps + (size_t) t0 * K::kStepCount, sc.cap,
                                         q, sc.attn_scratch, sc.attn + (size_t) t0 * s.q_width(), nb, stream);
            }
        }
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) N * s.nh, stream);   // the values are stored rotated: rotate the mix back
        // 6. sigmoid output gate (second half of each q_proj head row)
        K::native_qsa_gate_apply(sc.attn, q_proj, out, N * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_run: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_run");
}

// ---- graph-capturable decode
namespace {
__global__ void __launch_bounds__(32, 1) decode_pos_kernel(int32_t* pos, int32_t* steps, int p, int budget, int ixb) {
    const int i = threadIdx.x;
    if (i < 16) pos[i] = p;
    if (i == 0) {
        const int n_kv = p + 1;
        steps[K::kStepPos] = p;
        steps[K::kStepNKv] = n_kv;
        const int n_bid = div_pos_fast(n_kv, ixb);
        steps[K::kStepNBid] = n_bid;
        steps[K::kStepWidth] = min(n_kv, budget + (n_kv - n_bid * ixb));
    }
}

__global__ void __launch_bounds__(32, 1) decode_pos_inc_kernel(int32_t* __restrict__ pos, int32_t* __restrict__ steps, int budget, int ixb) {
    if (threadIdx.x != 0) return;
    const int p = steps[K::kStepPos] + 1;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        pos[i] = p;
    }
    const int n_kv = p + 1;
    steps[K::kStepPos] = p;
    steps[K::kStepNKv] = n_kv;
    const int n_bid = div_pos_fast(n_kv, ixb);
    steps[K::kStepNBid] = n_bid;
    steps[K::kStepWidth] = min(n_kv, budget + (n_kv - n_bid * ixb));
}
}  // namespace

size_t attn_decode_dev_bytes() { return 128; }
bool attn_decode_dev_assign(void* base, AttnDecodeDev& o) {
    if (!base) return false;
    o.pos = (int32_t*) base;
    o.steps = (int32_t*) ((uint8_t*) base + 64);
    return true;
}
void attn_decode_set_pos(const AttnShape& s, const AttnDecodeDev& d, int pos, cudaStream_t stream) {
    if (!d.pos || !d.steps || s.ixb <= 0) return;
    decode_pos_kernel<<<1, 32, 0, stream>>>(d.pos, d.steps, pos, s.ix_budget, s.ixb);
}

void attn_decode_inc_pos(const AttnShape& s, const AttnDecodeDev& d, cudaStream_t stream) {
    if (!d.pos || !d.steps || s.ixb <= 0) return;
    decode_pos_inc_kernel<<<1, 32, 0, stream>>>(d.pos, d.steps, s.ix_budget, s.ixb);
}

bool attn_decode_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnDecodeDev& d, const float* q_proj, const float* k_proj,
                     const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err) {
    if (!shape_ok(s, err)) return false;
    if (!q_proj || !k_proj || !v_proj || !idx_qk || !out || !d.pos || !d.steps) { err = "attn_decode_dev: null buffer"; return false; }
    if (s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_decode_dev: more than 16 rows per token"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        // N == 1: idx_qk is already contiguous [qi (qw) | raw (ixd)]; read directly to eliminate 10 split_idx launches/token (Delta-KLD = 0.0).
        K::native_qsa_rms_norm_rope(idx_qk, s.ixd, w.ixq_g, sc.qi, s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos, stream);
        if (st.kv_fmt == kKvFp16) K::kv_append_step(st.k_pool, st.v_pool, st.page_table, d.steps, sc.k, v_proj, q, stream);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, 1, d.steps, stream);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append(idx_qk + qw, d.steps + K::kStepPos, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, 1, sc.max_blocks, q, sc.sel_scores, stream);          // capacity grid (active = -1)
        K::qsa_block_topk(sc.sel_scores, d.steps, 1, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) s.nh, stream);
        K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, 1, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) s.nh, stream);
        K::native_qsa_gate_apply(sc.attn, q_proj, out, s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        char dbg[512];
        std::snprintf(dbg, sizeof dbg, " [q=%p qg=%p out=%p pos=%p stream=%p nh=%d nkv=%d hd=%d ixd=%d rot=%d scaling.type=%d base=%g]", (const void*) q_proj, (const void*) w.q_g,
                      (const void*) sc.q, (const void*) d.pos, (void*) stream, s.nh, s.nkv, s.hd, s.ixd, s.n_rot, (int) K::rope_scaling().type, K::rope_scaling().freq_base);
        err = std::string("attn_decode_dev: ") + e.what() + dbg;
        return false;
    }
    return launch_ok(err, "attn_decode_dev");
}

// ---- graph-capturable windows
namespace {
__device__ __forceinline__ void fill_win_pos_impl(const AttnShape& s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, int pos0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 16 * 16) {
        pos_q[i] = pos0 + min(div_pos_fast(i, s.nh), n - 1);
        pos_k[i] = pos0 + min(div_pos_fast(i, s.nkv), n - 1);
        pos_i[i] = pos0 + min(div_pos_fast(i, s.ixh), n - 1);
    }
    if (i < n) {
        const int n_kv = pos0 + i + 1;
        const int n_bid = div_pos_fast(n_kv, s.ixb);
        int32_t* r = steps + (size_t) i * K::kStepCount;
        r[K::kStepPos] = pos0 + i;
        r[K::kStepNKv] = n_kv;
        r[K::kStepNBid] = n_bid;
        r[K::kStepWidth] = min(n_kv, s.ix_budget + (n_kv - n_bid * s.ixb));
    }
}
__global__ void __launch_bounds__(256, 2) win_pos_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, int pos0, int n) {
    fill_win_pos_impl(s, pos_q, pos_k, pos_i, steps, pos0, n);
}
// fp16 KV append of n cells at the positions of the step records
__global__ void __launch_bounds__(256, 4) kv_append_win_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v, int n, int nkv, int hd,
                                     const int32_t* __restrict__ steps) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t nkv_hd = (size_t) nkv * hd;
    if (i >= (size_t) n * nkv_hd) return;
    const size_t t = i / nkv_hd;
    const int r = (int) (i - t * nkv_hd);
    const int h = r / hd, dd = r - h * hd;
    const int32_t pos_i = steps[t * K::kStepCount + K::kStepPos];
    if (pos_i < 0) return;
    const size_t cell = (size_t) pos_i;
    const size_t row = ((cell >> 2) * nkv + h) * 4 + (cell & 3);
    kp[row * hd + dd] = K::f16_from_f32(k[i]);
    vp[row * hd + dd] = K::f16_from_f32(v[i]);
}

// Vectorized float4 -> ushort4 FP16 window KV append (zero division, block-uniform cell/row in SGPRs, 128B MALL-aligned coalesced stores; bit-exact f16_from_f32).
__global__ void __launch_bounds__(256, 4) kv_append_win_vec4_kernel(uint16_t* __restrict__ kp, uint16_t* __restrict__ vp, const float* __restrict__ k, const float* __restrict__ v,
                                                                    int n, int nkv, int hd4, const int32_t* __restrict__ steps) {
    const int h = blockIdx.x;
    const int d4 = threadIdx.x;
    if (d4 >= hd4) return;
    const float4* __restrict__ k4 = reinterpret_cast<const float4*>(k);
    const float4* __restrict__ v4 = reinterpret_cast<const float4*>(v);
    ushort4* __restrict__ kp4 = reinterpret_cast<ushort4*>(kp);
    ushort4* __restrict__ vp4 = reinterpret_cast<ushort4*>(vp);
    for (int t = blockIdx.y; t < n; t += gridDim.y) {
        const int32_t pos_i = steps[(size_t) t * K::kStepCount + K::kStepPos];
        if (pos_i < 0) continue;
        const size_t src = ((size_t) t * nkv + h) * hd4 + d4;
        const float4 kv = k4[src];
        const float4 vv = v4[src];
        const size_t cell = (size_t) pos_i;
        const size_t dst = (((cell >> 2) * nkv + h) * 4 + (cell & 3)) * hd4 + d4;
        kp4[dst] = make_ushort4(K::f16_from_f32(kv.x), K::f16_from_f32(kv.y), K::f16_from_f32(kv.z), K::f16_from_f32(kv.w));
        vp4[dst] = make_ushort4(K::f16_from_f32(vv.x), K::f16_from_f32(vv.y), K::f16_from_f32(vv.z), K::f16_from_f32(vv.w));
    }
}

inline void launch_kv_append_win(uint16_t* kp, uint16_t* vp, const float* k, const float* v, int n, int nkv, int hd, const int32_t* steps, cudaStream_t st) {
    if (!kp || !vp || !k || !v || !steps || n <= 0 || nkv <= 0 || hd <= 0) return;
    if ((hd & 3) == 0 && hd <= 1024 && is_aligned16(k) && is_aligned16(v) && is_aligned8(kp) && is_aligned8(vp)) {
        const int hd4 = hd >> 2;
        const int gy = n < 65535 ? n : 65535;
        kv_append_win_vec4_kernel<<<dim3((unsigned) nkv, (unsigned) gy), (unsigned) hd4, 0, st>>>(kp, vp, k, v, n, nkv, hd4, steps);
        return;
    }
    kv_append_win_kernel<<<(unsigned) (((size_t) n * nkv * hd + 255) / 256), 256, 0, st>>>(kp, vp, k, v, n, nkv, hd, steps);
}
// positions of the commit's re-append: the first *keep tokens keep their position, the others become -1 (the append skips out-of-range positions)
__global__ void __launch_bounds__(32, 1) commit_pos_kernel(int32_t* posc, const int32_t* steps, const int32_t* keep, int n) {
    const int t = threadIdx.x;
    if (t < n) posc[t] = t < *keep ? steps[t * K::kStepCount + K::kStepPos] : -1;
}
}  // namespace

size_t attn_win_dev_bytes(const AttnShape&) { return 4096; }
bool attn_win_dev_assign(const AttnShape&, void* base, AttnWinDev& o) {
    if (!base) return false;
    uint8_t* p = (uint8_t*) base;
    o.pos_q = (int32_t*) p;  p += 1024;
    o.pos_k = (int32_t*) p;  p += 1024;
    o.pos_i = (int32_t*) p;  p += 1024;
    o.steps = (int32_t*) p;  p += 512;
    o.posc = (int32_t*) p;
    return true;
}
void attn_win_set_pos(const AttnShape& s, const AttnWinDev& d, int pos0, int n, cudaStream_t stream) {
    if (n <= 0 || s.nh <= 0 || s.nkv <= 0 || s.ixh <= 0 || s.ixb <= 0 || !d.pos_q || !d.pos_k || !d.pos_i || !d.steps) return;
    win_pos_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0, n);
}
// the same with the first position in DEVICE memory: *pos0_dev + add (MTP drafter: the position depends on the accepted count of the window before)
namespace {
__global__ void __launch_bounds__(256, 2) win_pos_dev_kernel(const AttnShape s, int32_t* pos_q, int32_t* pos_k, int32_t* pos_i, int32_t* steps, const int32_t* pos0p, int add, int n) {
    const int64_t pos0_raw = static_cast<int64_t>(*pos0p) + static_cast<int64_t>(add);
    const int pos0 = pos0_raw < 0 ? 0 : static_cast<int>(pos0_raw);
    fill_win_pos_impl(s, pos_q, pos_k, pos_i, steps, pos0, n);
}
}  // namespace
void attn_win_set_pos_dev(const AttnShape& s, const AttnWinDev& d, const int32_t* pos0_dev, int add, int n, cudaStream_t stream) {
    if (n <= 0 || s.nh <= 0 || s.nkv <= 0 || s.ixh <= 0 || s.ixb <= 0 || !pos0_dev || !d.pos_q || !d.pos_k || !d.pos_i || !d.steps) return;
    win_pos_dev_kernel<<<1, 256, 0, stream>>>(s, d.pos_q, d.pos_k, d.pos_i, d.steps, pos0_dev, add, n);
}

bool attn_window_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const float* q_proj,
                     const float* k_proj, const float* v_proj, const float* idx_qk, float* out, cudaStream_t stream, std::string& err, bool preserve_tail) {
    if (!shape_ok(s, err)) return false;
    if (!q_proj || !k_proj || !v_proj || !idx_qk || !out || !d.pos_q || !d.pos_k || !d.pos_i || !d.steps) { err = "attn_window_dev: null buffer"; return false; }
    if (n < 1 || n > kAttnVerifyMax || n > sc.max_n || s.nh > 16 || s.nkv > 16 || s.ixh > 16) { err = "attn_window_dev: n out of range"; return false; }
    const K::QsaShapes q = qshapes(s);
    const int qw = s.ixh * s.ixd;
    try {
        K::native_qsa_rms_norm_rope(q_proj, 2 * s.hd, w.q_g, sc.q, n * s.nh, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_q, stream);
        K::native_qsa_rms_norm_rope(k_proj, s.hd, w.k_g, sc.k, n * s.nkv, s.hd, s.n_rot, kEps, K::rope_scaling(), d.pos_k, stream);
        const bool raw_legacy_copy = attn_raw_legacy_copy_enabled();
        const bool direct_raw = !raw_legacy_copy;
        float* const raw_dst = direct_raw ? vb.raw : sc.raw;
        launch_split_idx(idx_qk, sc.qi, raw_dst, n, qw, s.ixd, stream);
        K::native_qsa_rms_norm_rope(sc.qi, s.ixd, w.ixq_g, sc.qi, n * s.ixh, s.ixd, s.n_rot, kEps, K::rope_scaling(), d.pos_i, stream);
        if (st.kv_fmt == kKvFp16) launch_kv_append_win(st.k_pool, st.v_pool, sc.k, v_proj, n, s.nkv, s.hd, d.steps, stream);
        else kv_append_fmt(s, st, sc, sc.k, v_proj, n, d.steps, stream);   // --kv int8 | fp8 | k8v4 | q4_0: the window's cells go through the format's own append (device step records)
        if (st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.q, (int64_t) n * s.nh, stream);   // <Hq, Hk> = <q, k>
        // Wave 11: when preserve_tail is true (verify+commit pair), run speculative indexer append on vb.tail_save
        // so st.ix_tail stays untouched and attn_window_commit_dev skips 10x per-round restore D2D copies.
        const bool tail_legacy_copy = attn_tail_legacy_copy_enabled();
        const bool use_scratch_tail = preserve_tail && !tail_legacy_copy;
        if (preserve_tail || tail_legacy_copy) {
            cudaMemcpyAsync(vb.tail_save, st.ix_tail, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        }
        if (!direct_raw) {
            cudaMemcpyAsync(vb.raw, sc.raw, (size_t) n * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        }
        const K::QsaIndexerBuffers ib{use_scratch_tail ? vb.tail_save : st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(raw_dst, d.steps + K::kStepPos, K::kStepCount, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
        K::qsa_block_scores(st.ix_pooled, st.ix_dead, sc.qi, d.steps, n, sc.max_blocks, q, sc.sel_scores, stream);             // capacity grid (active = -1)
        K::qsa_block_topk(sc.sel_scores, d.steps, n, sc.max_blocks, sc.cap, q, sc.sel_ids, stream);
        // Removed dead k5v4_flash_decode_sink_eligible call.
        K::qsa_decode_attn_batch(sc.q, pools_of(st), sc.sel_ids, d.steps, sc.cap, q, sc.attn_scratch, sc.attn, n, stream);
        if (st.kv_fmt == kKvK8V4 || st.kv_fmt == kKvQ4) K::fwht256_inplace_cuda(sc.attn, (int64_t) n * s.nh, stream);   // the values are stored rotated: rotate the mix back
        K::native_qsa_gate_apply(sc.attn, q_proj, out, n * s.nh, s.hd, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_dev");
}

bool attn_window_commit_dev(const AttnShape& s, const AttnWeights& w, const AttnState& st, const AttnWinDev& d, const AttnVerifyBuf& vb, int n, const int32_t* keep_dev,
                            cudaStream_t stream, std::string& err, bool tail_preserved) {
    if (n < 1 || n > kAttnVerifyMax) { err = "attn_window_commit_dev: n out of range"; return false; }
    if (!keep_dev || !d.posc || !d.steps || !vb.raw) { err = "attn_window_commit_dev: null buffer"; return false; }
    const K::QsaShapes q = qshapes(s);
    try {
        if (!tail_preserved || attn_tail_legacy_copy_enabled()) {
            const cudaError_t ce = cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
            if (ce != cudaSuccess) { err = std::string("attn_window_commit_dev(tail copy): ") + cudaGetErrorString(ce); return false; }
        }
        commit_pos_kernel<<<1, 32, 0, stream>>>(d.posc, d.steps, keep_dev, n);
        const K::QsaIndexerBuffers ib{st.ix_tail, st.ix_dead, st.ix_pooled, st.ix_block_pos};
        K::native_qsa_indexer_append_steps(vb.raw, d.posc, 1, n, 0, w.ixk_g, kEps, ib, q, st.max_ctx, K::rope_scaling(), stream);
    } catch (const std::exception& e) {
        err = std::string("attn_window_commit_dev: ") + e.what();
        return false;
    }
    return launch_ok(err, "attn_window_commit_dev");
}

bool attn_rollback(const AttnShape& s, const AttnWeights& w, const AttnState& st, AttnScratch& sc, AttnVerifyBuf& vb, int n_keep, cudaStream_t stream, std::string& err,
                   const AttnOptions& opt) {
    if (n_keep < 0 || n_keep > vb.n) { err = "attn_rollback: n_keep out of range"; return false; }
    try {
        if (attn_tail_legacy_copy_enabled()) {
            cudaMemcpyAsync(st.ix_tail, vb.tail_save, (size_t) kTail * s.ixd * 4, cudaMemcpyDeviceToDevice, stream);
        }
        if (n_keep > 0) indexer_append(s, w, st, sc, vb.raw, n_keep, vb.pos0, opt, stream);
    } catch (const std::exception& e) {
        err = std::string("attn_rollback: ") + e.what();
        return false;
    }
    vb.n = 0;
    return launch_ok(err, "attn_rollback");
}

}  // namespace strata::q4lite
