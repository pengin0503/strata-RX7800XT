// src/kernels/cuda/verify_kernels_head.cuh - Head/argmax/MTP/LoRA kernels (included by verify_kernels.cu inside strata::kernels).
#pragma once

namespace {

__global__ void __launch_bounds__(64) map_ids_kernel(int32_t* ids, const int32_t* __restrict__ table, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) ids[i] = table[ids[i]];
}

__device__ __forceinline__ float row_top_prob_accum(const float* __restrict__ l, int n_vocab, int vt, float m) {
    float s = 0.0f;
    if (((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && n_vocab >= 4) {
        const int n4 = n_vocab >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(l);
#if defined(__HIPCC__)
#pragma unroll 4
#endif
        for (int v4 = vt; v4 < n4; v4 += 1024) {
            const float4 q = __ldg(l4 + v4);
            s += __expf(q.x - m);
            s += __expf(q.y - m);
            s += __expf(q.z - m);
            s += __expf(q.w - m);
        }
        const int tail = (n4 << 2) + vt;
        if (tail < n_vocab) s += __expf(l[tail] - m);
    } else {
#if defined(__HIPCC__)
#pragma unroll 8
#endif
        for (int i = vt; i < n_vocab; i += 1024) s += __expf(l[i] - m);
    }
    return s;
}

__global__ void __launch_bounds__(1024) row_top_prob_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                                    float* __restrict__ probs) {
    __shared__ __align__(16) float part[32];
    const int t = blockIdx.x;
    const int32_t id = ids[t];
    if (id < 0 || id >= n_vocab) {
        if (threadIdx.x == 0) probs[t] = 0.0f;
        return;
    }
    const float* l = logits + (size_t) t * n_vocab;
    const float m = l[id];
    float s = row_top_prob_accum(l, n_vocab, (int) threadIdx.x, m);
    s = vk_warp_sum_f32(s);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = s;
    STRATA_HIP_LDS_BARRIER();
#if !defined(STRATA_HIP_GFX906)
    if (threadIdx.x < 32) {
        const int nw = (int) (blockDim.x >> 5);
        float tot = ((int) threadIdx.x < nw) ? part[threadIdx.x] : 0.0f;
        tot = vk_warp_sum_f32(tot);
        if (threadIdx.x == 0) probs[t] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
    }
#else
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tot += part[w];
        probs[t] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
    }
#endif
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) mtp_select_kernel(const float* __restrict__ R_src, int64_t stride, const int32_t* __restrict__ ids,
                                  const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                  int32_t* __restrict__ tok_dst, int32_t* out, int j, const float* probs, float* out_p) {
    const int row = *row_dev;
    if (row < 0) return;
    const float* s = R_src + (size_t) row * stride;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t step = (int64_t) gridDim.x * blockDim.x;
    if (((reinterpret_cast<uintptr_t>(R_dst) | reinterpret_cast<uintptr_t>(s)) & 15u) == 0u && stride >= 4) {
        const int64_t n4 = stride >> 2;
        float4* d4 = reinterpret_cast<float4*>(R_dst);
        const float4* s4 = reinterpret_cast<const float4*>(s);
#if defined(__HIPCC__)
#pragma unroll 4
#endif
        for (int64_t i = i0; i < n4; i += step) d4[i] = __ldg(s4 + i);
        for (int64_t i = (n4 << 2) + i0; i < stride; i += step) R_dst[i] = s[i];
    } else {
        for (int64_t i = i0; i < stride; i += step) R_dst[i] = s[i];
    }
    __syncthreads();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int32_t tok = ids[row];
        *tok_dst = tok;
        if (probs != nullptr && out_p != nullptr) ((volatile float*) out_p)[j] = probs[row];
        __threadfence_system();
        if (out != nullptr) ((volatile int32_t*) out)[j] = tok;
    }
}

// --pipeline-windows: the drafter's chain, teacher forced (see force_token)
__global__ void __launch_bounds__(1) force_token_kernel(int32_t* tok, const int32_t* force, int j) {
    const int32_t f = ((const volatile int32_t*) force)[j];
    if (f >= 0) *tok = f;
}


}  // namespace

namespace {
__device__ __forceinline__ void copy_row_to_first_buf(float* buf, int64_t n, int64_t row, int64_t i0, int64_t st) {
    float* src = buf + row * n;
    if (((reinterpret_cast<uintptr_t>(buf) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u && n >= 4) {
        const int64_t n4 = n >> 2;
        float4* d4 = reinterpret_cast<float4*>(buf);
        const float4* s4 = reinterpret_cast<const float4*>(src);
        for (int64_t i = i0; i < n4; i += st) d4[i] = __ldg(s4 + i);
        for (int64_t i = (n4 << 2) + i0; i < n; i += st) buf[i] = src[i];
    } else {
        for (int64_t i = i0; i < n; i += st) buf[i] = src[i];
    }
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) copy_row_to_first_kernel(const int32_t* __restrict__ row_dev, float* a, int64_t a_n, float* b,
                                         int64_t b_n, uint32_t* q, int64_t q_words) {
    const int64_t row = *row_dev;
    if (row <= 0) return;
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    copy_row_to_first_buf(a, a_n, row, i0, st);
    copy_row_to_first_buf(b, b_n, row, i0, st);
    // Shelf mtp_batch_ops.hip copy_bytes_vec pattern: 16B uint4 vectorized copy when both dst and src
    // are 16-byte aligned (true for all even Q8_1 block counts, e.g. N=2048 -> 2304 B), else uint32_t.
    uint32_t* q_src = q + row * q_words;
    if (((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(q_src)) & 15u) == 0u && q_words >= 4) {
        const int64_t q4 = q_words >> 2;
        uint4* d4 = reinterpret_cast<uint4*>(q);
        const uint4* s4 = reinterpret_cast<const uint4*>(q_src);
        for (int64_t i = i0; i < q4; i += st) d4[i] = __ldg(s4 + i);
        for (int64_t i = (q4 << 2) + i0; i < q_words; i += st) q[i] = q_src[i];
    } else {
        for (int64_t i = i0; i < q_words; i += st) q[i] = q_src[i];
    }
}
}  // namespace

void copy_mtp_row_to_first(const int32_t* row_dev, float* a, int64_t a_n, float* b, int64_t b_n,
                           uint8_t* q, int64_t q_bytes, void* stream) {
    copy_row_to_first_kernel<<<16, 256, 0, (cudaStream_t) stream>>>(
        row_dev, a, a_n, b, b_n, reinterpret_cast<uint32_t*>(q), q_bytes / 4);
    check("copy_mtp_row_to_first");
}

void mtp_select(const float* R_src, int64_t R_stride, const int32_t* ids, const int32_t* row_dev, float* R_dst,
                int32_t* tok_dst, int32_t* out, int j, void* stream, const float* probs, float* out_p) {
    mtp_select_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(R_src, R_stride, ids, row_dev, R_dst, tok_dst, out, j,
                                                            probs, out_p);
    check("mtp_select");
}

void force_token(int32_t* tok, const int32_t* force, int j, void* stream) {
    force_token_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(tok, force, j);
    check("force_token");
}

void map_ids(int32_t* ids, const int32_t* table, int n, void* stream) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 63) / 64);
    map_ids_kernel<<<blocks, 64, 0, (cudaStream_t) stream>>>(ids, table, n);
    check("map_ids");
}

void row_top_prob(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    row_top_prob_kernel<<<(unsigned) n_rows, 1024, 0, (cudaStream_t) stream>>>(logits, n_vocab, ids, probs);
    check("row_top_prob");
}


#if !defined(STRATA_HIP_GFX906)   // wave32 kernels (CUDA and RDNA HIP; wave64 gfx906 keeps the one-block kernels)
namespace {

#if defined(__HIPCC__)
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 32;   // RDNA HIP (#3264): single-warp blocks, no block barrier
#else
constexpr int kArgMaxBlocks = 128, kArgThreads = 256, kTopBlocks = 8;
#endif

// the larger value, on equality the lower index: sampler_greedy_kernel's order
__device__ __forceinline__ void arg_take(float ov, int oi, float& bv, int& bi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template<int kMaxOff = 16>
__device__ __forceinline__ void arg_warp_reduce(float& bv, int& bi) {
    if constexpr (kMaxOff >= 16) arg_take(vk_shfl_xor_f32<16>(bv), vk_shfl_xor_i32<16>(bi), bv, bi);
    if constexpr (kMaxOff >= 8)  arg_take(vk_shfl_xor_f32<8>(bv),  vk_shfl_xor_i32<8>(bi),  bv, bi);
    if constexpr (kMaxOff >= 4)  arg_take(vk_shfl_xor_f32<4>(bv),  vk_shfl_xor_i32<4>(bi),  bv, bi);
    if constexpr (kMaxOff >= 2)  arg_take(vk_shfl_xor_f32<2>(bv),  vk_shfl_xor_i32<2>(bi),  bv, bi);
    if constexpr (kMaxOff >= 1)  arg_take(vk_shfl_xor_f32<1>(bv),  vk_shfl_xor_i32<1>(bi),  bv, bi);
}

// a block's (value, index) pick, in thread 0; `none` is the index of no candidate
template<bool Guard>
__device__ __forceinline__ void arg_block(float& bv, int& bi, int none, int& bad, float* sv, int* si) {
    arg_warp_reduce(bv, bi);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    // Carry a Wave32 any-vote in the sign bit of the local winner.
    // Use the existing LDS exchange/barrier, not a second block reduction.
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    constexpr unsigned long long kVkWarpMask = 0xffffffffull;
#else
    constexpr unsigned int kVkWarpMask = 0xffffffffu;
#endif
    if constexpr (Guard) bi = guarded_head::pack(bi, __any_sync(kVkWarpMask, bad) != 0);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        const int nw = (int) (blockDim.x >> 5);
        bv = lane < nw ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < nw ? si[lane] : none;
        if constexpr (Guard) {
            bad = __any_sync(kVkWarpMask, bi < 0);
            bi = guarded_head::unpack(bi);
        }
        arg_warp_reduce<kArgThreads <= 256 ? 4 : 16>(bv, bi);
    }
}

// A row's scratch, whatever the launch's row count (one scratch serves windows of every size): its counter, then
// the blocks' values and indices.
struct ArgRow {
    unsigned counter;
    unsigned pad[3];
    float v[kArgMaxBlocks];
    int i[kArgMaxBlocks];
};

// grid (blocks, rows): block b scans [b * per_block, +per_block) of its row
template<bool Guard>
__device__ __forceinline__ void argmax_body(const float* __restrict__ logits, int n, int per_block, int idx_offset,
                                           ArgRow* __restrict__ rows, float* __restrict__ out_val, int32_t* out,
                                           uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    unsigned* counter = &rows[row].counter;
    float* pv = rows[row].v;
    int* pi = rows[row].i;
    const float* l = logits + (size_t) row * n;
    int lo, hi;
    if constexpr (Guard) {
        const guarded_head::Plan layout{per_block, nb / guarded_head::stripes};
        const auto range = layout.range(b, n);
        lo = range.first; hi = range.end;
    } else {
        lo = b * per_block; hi = min(n, lo + per_block);
    }
    int bad = 0;
    float bv = __int_as_float(0xff800000);   // -inf
    int bi = n;
    const bool aligned4 = ((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && ((hi - lo) >= 4);
    if (aligned4) {
        const int lo4 = (lo + 3) & ~3;
        const int hi4 = hi & ~3;
        for (int v = lo + (int) threadIdx.x; v < lo4; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
        const float4* l4 = reinterpret_cast<const float4*>(l);
        const int v4_lo = lo4 >> 2;
        const int v4_hi = hi4 >> 2;
        for (int v4 = v4_lo + (int) threadIdx.x; v4 < v4_hi; v4 += (int) blockDim.x) {
            const float4 q = __ldg(l4 + v4);
            const int base = v4 << 2;
            if constexpr (Guard) {
                bad |= guarded_head::nonfinite(__float_as_uint(q.x)) |
                       guarded_head::nonfinite(__float_as_uint(q.y)) |
                       guarded_head::nonfinite(__float_as_uint(q.z)) |
                       guarded_head::nonfinite(__float_as_uint(q.w));
            }
            if (q.x > bv) { bv = q.x; bi = base; }
            if (q.y > bv) { bv = q.y; bi = base + 1; }
            if (q.z > bv) { bv = q.z; bi = base + 2; }
            if (q.w > bv) { bv = q.w; bi = base + 3; }
        }
        for (int v = hi4 + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
    } else {
        for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
    }
    // The publication barrier below also ends the first use of these
    // arrays. Reuse the same exchange in the last CTA's final reduction.
    __shared__ __align__(16) float sv[32];
    __shared__ __align__(16) int si[32];
    arg_block<Guard>(bv, bi, n, bad, sv, si);
    __shared__ bool last;
    if (threadIdx.x == 0) {
        pv[b] = bv;
        pi[b] = Guard ? guarded_head::pack(bi, bad != 0) : bi;
        __threadfence();
        last = atomicAdd(counter, 1u) == (unsigned) (nb - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    bv = __int_as_float(0xff800000);
    bi = n;
    if ((int) threadIdx.x < nb) {
        bv = ((volatile const float*) pv)[threadIdx.x];
        bi = ((volatile const int*) pi)[threadIdx.x];
        if constexpr (Guard) bi = guarded_head::unpack(bi);
    }
    if constexpr (Guard) {
        // The same last-CTA fence that publishes the partial argmax also
        // publishes the sign bits. Overwrite ALL flags, even on clean replay.
        if ((int) threadIdx.x < kNonfiniteBlocks) {
            int any_bad = 0;
            for (int i = (int) threadIdx.x; i < nb; i += kNonfiniteBlocks)
                any_bad |= ((volatile const int*) pi)[i] < 0;
            flags[(size_t) row * kNonfiniteBlocks + threadIdx.x] = (uint32_t) any_bad;
        }
    }
    arg_block<false>(bv, bi, n, bad, sv, si);
    if (threadIdx.x == 0) {
        if (out_val != nullptr) out_val[row] = bv;
        out[row] = bi < n ? (bi + idx_offset) : idx_offset;   // no value above -inf: first index in slice
        *counter = 0;
    }
}

#if defined(__HIPCC__)
__global__ void __launch_bounds__(kArgThreads, 2)
#else
__global__ void __launch_bounds__(kArgThreads)
#endif
argmax_rows_kernel(const float* __restrict__ logits, int n, int per_block, int idx_offset,
                                   ArgRow* __restrict__ rows, float* __restrict__ out_val, int32_t* out) {
    argmax_body<false>(logits, n, per_block, idx_offset, rows, out_val, out, nullptr);
}

#if defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(kArgThreads, 2)
guarded_argmax_rows_kernel(const float* __restrict__ logits, int n, int span, ArgRow* __restrict__ rows,
                           int32_t* out, uint32_t* flags) {
    argmax_body<true>(logits, n, span, 0, rows, nullptr, out, flags);
}
#endif

// Shelf zero-atomic 2-pass Wave32 hierarchical argmax (eliminates atomicAdd + __threadfence() MALL stalls on gfx1101).
template<bool Guard>
__device__ __forceinline__ void argmax_pass1_body(const float* __restrict__ logits, int n, int per_block,
                                                  ArgRow* __restrict__ rows) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x, nb = (int) gridDim.x;
    const float* l = logits + (size_t) row * n;
    int lo, hi;
    if constexpr (Guard) {
        const guarded_head::Plan layout{per_block, nb / guarded_head::stripes};
        const auto range = layout.range(b, n);
        lo = range.first; hi = range.end;
    } else {
        lo = b * per_block; hi = min(n, lo + per_block);
    }
    int bad = 0;
    float bv = __int_as_float(0xff800000);
    int bi = n;
    if (((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && ((hi - lo) >= 4)) {
        const int lo4 = (lo + 3) & ~3;
        const int hi4 = hi & ~3;
        for (int v = lo + (int) threadIdx.x; v < lo4; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
        const float4* l4 = reinterpret_cast<const float4*>(l);
        const int v4_hi = hi4 >> 2;
        for (int v4 = (lo4 >> 2) + (int) threadIdx.x; v4 < v4_hi; v4 += (int) blockDim.x) {
            const float4 q = __ldg(l4 + v4);
            const int base = v4 << 2;
            if constexpr (Guard) {
                bad |= guarded_head::nonfinite(__float_as_uint(q.x)) |
                       guarded_head::nonfinite(__float_as_uint(q.y)) |
                       guarded_head::nonfinite(__float_as_uint(q.z)) |
                       guarded_head::nonfinite(__float_as_uint(q.w));
            }
            if (q.x > bv) { bv = q.x; bi = base; }
            if (q.y > bv) { bv = q.y; bi = base + 1; }
            if (q.z > bv) { bv = q.z; bi = base + 2; }
            if (q.w > bv) { bv = q.w; bi = base + 3; }
        }
        for (int v = hi4 + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
    } else {
        for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x) {
            const float s = l[v];
            if constexpr (Guard) bad |= guarded_head::nonfinite(__float_as_uint(s));
            if (s > bv) { bv = s; bi = v; }
        }
    }
    __shared__ __align__(16) float sv[8];
    __shared__ __align__(16) int si[8];
    arg_block<Guard>(bv, bi, n, bad, sv, si);
    if (threadIdx.x == 0) {
        rows[row].v[b] = bv;
        rows[row].i[b] = Guard ? guarded_head::pack(bi, bad != 0) : bi;
    }
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(kArgThreads, 2)
argmax_rows_pass1_kernel(const float* __restrict__ logits, int n, int per_block, ArgRow* __restrict__ rows) {
    argmax_pass1_body<false>(logits, n, per_block, rows);
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(32, 8)
argmax_rows_pass2_kernel(const ArgRow* __restrict__ rows, int nb, int n, int idx_offset,
                         float* __restrict__ out_val, int32_t* __restrict__ out) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    float bv = __int_as_float(0xff800000);
    int bi = n;
    for (int i = lane; i < nb; i += 32) {
        arg_take(rows[row].v[i], rows[row].i[i], bv, bi);
    }
    arg_warp_reduce<16>(bv, bi);
    if (lane == 0) {
        if (out_val != nullptr) out_val[row] = bv;
        out[row] = bi < n ? (bi + idx_offset) : idx_offset;
    }
}

#if defined(STRATA_USE_HIP)
__global__ void STRATA_VK_LAUNCH_BOUNDS(kArgThreads, 2)
guarded_argmax_pass1_kernel(const float* __restrict__ logits, int n, int span, ArgRow* __restrict__ rows) {
    argmax_pass1_body<true>(logits, n, span, rows);
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(128, 4)
guarded_argmax_pass2_kernel(const ArgRow* __restrict__ rows, int nb, int n,
                            int32_t* __restrict__ out, uint32_t* __restrict__ flags) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float bv = __int_as_float(0xff800000);
    int bi = n;
    if (tid < nb) {
        bv = rows[row].v[tid];
        bi = guarded_head::unpack(rows[row].i[tid]);
    }
    if (tid < kNonfiniteBlocks) {
        int any_bad = 0;
        for (int i = tid; i < nb; i += kNonfiniteBlocks) {
            any_bad |= (rows[row].i[i] < 0);
        }
        flags[(size_t) row * kNonfiniteBlocks + tid] = (uint32_t) any_bad;
    }
    __shared__ __align__(16) float sv[4];
    __shared__ __align__(16) int si[4];
    int dummy_bad = 0;
    arg_block<false>(bv, bi, n, dummy_bad, sv, si);
    if (tid == 0) {
        out[row] = bi < n ? bi : 0;
    }
}
#endif

__global__ void __launch_bounds__(256) argmax_merge_halves_kernel(const float* __restrict__ v0, const int32_t* __restrict__ i0,
                                           const float* __restrict__ v1, const int32_t* __restrict__ i1,
                                           int n_rows, int32_t* __restrict__ out) {
    const int r = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (r >= n_rows) return;
    const float a = v0[r], b = v1[r];
    const float ninf = __int_as_float(0xff800000);
    const bool a_ok = a > ninf;
    const bool b_ok = b > ninf;
    if (!a_ok && !b_ok) { out[r] = 0; return; }
    out[r] = (!a_ok || (b_ok && (b > a || (b == a && i1[r] < i0[r])))) ? i1[r] : i0[r];
}

// a row's top-probability scratch: its counter, then its 32 warps' sums
struct TopRow {
    unsigned counter;
    unsigned pad[3];
    float parts[32];
};

// grid (kTopBlocks, rows), 1024 / kTopBlocks threads: thread j of block b is row_top_prob's thread b * blockDim + j
template <bool Map, typename Id>
__global__ void STRATA_VK_LAUNCH_BOUNDS(1024 / kTopBlocks, 4) row_top_prob_split_kernel(const float* __restrict__ logits, int n_vocab, Id* __restrict__ ids,
                                          float* __restrict__ probs, TopRow* __restrict__ rows,
                                          const int32_t* __restrict__ dvocab) {
    const int row = (int) blockIdx.y;
    const int32_t id = ids[row];
    if (id < 0 || id >= n_vocab) {
        if (blockIdx.x == 0 && threadIdx.x == 0) probs[row] = 0.0f;
        return;
    }
    float* parts = rows[row].parts;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[id];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = row_top_prob_accum(l, n_vocab, vt, m);
    s = vk_warp_sum_f32(s);
    if ((threadIdx.x & 31) == 0) parts[vt >> 5] = s;
    __threadfence();
    if (blockDim.x > 32) __syncthreads();
    if (threadIdx.x >= 32) return;
    int is_last = 0;
    if (threadIdx.x == 0) {
        is_last = (atomicAdd(&rows[row].counter, 1u) == (unsigned) (gridDim.x - 1)) ? 1 : 0;
    }
#if STRATA_VK_DPP_W32
    is_last = __builtin_amdgcn_readfirstlane(is_last);
#elif defined(__HIPCC__)
    is_last = __shfl(is_last, 0, 32);
#else
    is_last = __shfl_sync(0xffffffffu, is_last, 0);
#endif
    if (!is_last) return;
    __threadfence();
    float tot = ((volatile const float*) parts)[threadIdx.x];
    tot = vk_warp_sum_f32(tot);
    if (threadIdx.x == 0) {
        probs[row] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        // Every block consumed the local ID before publishing its partials.
        // Only the last block can safely replace it with the full-vocabulary ID.
        if constexpr (Map) ids[row] = dvocab[id];
        rows[row].counter = 0;
    }
}

// Shelf zero-atomic 2-pass Wave32 row_top_prob (eliminates atomicAdd + dual __threadfence() on gfx1101).
__global__ void STRATA_VK_LAUNCH_BOUNDS(1024 / kTopBlocks, 4)
row_top_prob_pass1_kernel(const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ ids,
                          TopRow* __restrict__ rows) {
    const int row = (int) blockIdx.y;
    const int32_t id = ids[row];
    if (id < 0 || id >= n_vocab) return;
    const float* l = logits + (size_t) row * n_vocab;
    const float m = l[id];
    const int vt = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    float s = row_top_prob_accum(l, n_vocab, vt, m);
    s = vk_warp_sum_f32(s);
    if ((threadIdx.x & 31) == 0) rows[row].parts[vt >> 5] = s;
}

template <bool Map, typename Id>
__global__ void STRATA_VK_LAUNCH_BOUNDS(32, 8)
row_top_prob_pass2_kernel(const TopRow* __restrict__ rows, int n_vocab, Id* __restrict__ ids,
                          float* __restrict__ probs, const int32_t* __restrict__ dvocab) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const int32_t id = ids[row];
    if (id < 0 || id >= n_vocab) {
        if (lane == 0) probs[row] = 0.0f;
        return;
    }
    float tot = rows[row].parts[lane];
    tot = vk_warp_sum_f32(tot);
    if (lane == 0) {
        probs[row] = (tot > 0.0f && isfinite(tot)) ? (1.0f / tot) : 0.0f;
        if constexpr (Map) ids[row] = dvocab[id];
    }
}

// Wave S2 (STRATA_QWEN4_DRAFT_HEAD2=1, opt-in, default OFF, Delta-KLD=0.0):
// Zero-atomic 2-pass Wave32 fused argmax + top-1 softmax probability + optional dvocab id mapping.
// Uses Wave32 DPP / __shfl_xor_sync with lowest-index tie-break, zero atomicAdd, zero __threadfence().
constexpr int kDraftHead2MaxBlocks = 64;
constexpr int kDraftHead2Threads = 256;   // 8 Wave32 warps

struct DraftHead2Row {
    float max_val[kDraftHead2MaxBlocks];
    int32_t max_idx[kDraftHead2MaxBlocks];
    float sum_exp[kDraftHead2MaxBlocks];
};
static_assert(sizeof(DraftHead2Row) <= sizeof(ArgRow),
              "DraftHead2Row must fit inside argmax_rows scratch per row");

__device__ __forceinline__ void draft_head2_combine(float& bv, int32_t& bi, float& bs,
                                                    float ov, int32_t oi, float os, int32_t none) {
    if (oi >= none || isnan(ov)) return;
    if (bi >= none || isnan(bv)) {
        bv = ov;
        bi = oi;
        bs = os;
        return;
    }
    if (ov > bv) {
        bs = bs * __expf(bv - ov) + os;
        bv = ov;
        bi = oi;
    } else if (bv > ov) {
        bs = bs + os * __expf(ov - bv);
    } else {
        // Equal maxima (both > -inf): lowest-index tie-break, add rescaled sums without inf - inf
        bs = bs + os;
        if (oi < bi) bi = oi;
    }
}

template <int kMaxOff = 16>
__device__ __forceinline__ void draft_head2_warp_reduce(float& bv, int32_t& bi, float& bs, int32_t none) {
    if constexpr (kMaxOff >= 16)
        draft_head2_combine(bv, bi, bs, vk_shfl_xor_f32<16>(bv), vk_shfl_xor_i32<16>(bi), vk_shfl_xor_f32<16>(bs), none);
    if constexpr (kMaxOff >= 8)
        draft_head2_combine(bv, bi, bs, vk_shfl_xor_f32<8>(bv), vk_shfl_xor_i32<8>(bi), vk_shfl_xor_f32<8>(bs), none);
    if constexpr (kMaxOff >= 4)
        draft_head2_combine(bv, bi, bs, vk_shfl_xor_f32<4>(bv), vk_shfl_xor_i32<4>(bi), vk_shfl_xor_f32<4>(bs), none);
    if constexpr (kMaxOff >= 2)
        draft_head2_combine(bv, bi, bs, vk_shfl_xor_f32<2>(bv), vk_shfl_xor_i32<2>(bi), vk_shfl_xor_f32<2>(bs), none);
    if constexpr (kMaxOff >= 1)
        draft_head2_combine(bv, bi, bs, vk_shfl_xor_f32<1>(bv), vk_shfl_xor_i32<1>(bi), vk_shfl_xor_f32<1>(bs), none);
}

__device__ __forceinline__ void draft_head2_push(float x, int32_t v, float& bv, int32_t& bi, float& bs, int n_vocab) {
    if (x > bv) {
        bs = (bi < n_vocab) ? (bs * __expf(bv - x) + 1.0f) : 1.0f;
        bv = x;
        bi = v;
    } else if (x < bv) {
        bs += __expf(x - bv);
    } else if (x == bv && bi < n_vocab) {
        if (v < bi) bi = v;
        bs += 1.0f;
    }
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(kDraftHead2Threads, 2)
draft_head2_pass1_kernel(const float* __restrict__ logits, int n_vocab, int per_block,
                         DraftHead2Row* __restrict__ rows) {
    constexpr int kWarps = kDraftHead2Threads / 32;
    __shared__ __align__(16) float sm[kWarps];
    __shared__ __align__(16) int32_t si[kWarps];
    __shared__ __align__(16) float ss[kWarps];

    const int row = (int) blockIdx.y;
    const int b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * (size_t) n_vocab;
    const int lo = b * per_block;
    const int hi = min(n_vocab, lo + per_block);

    float bv = __int_as_float(0xff800000);   // -inf
    int32_t bi = n_vocab;
    float bs = 0.0f;

    if (((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && ((hi - lo) >= 4)) {
        const int lo4 = (lo + 3) & ~3;
        const int hi4 = hi & ~3;
        for (int v = lo + (int) threadIdx.x; v < lo4; v += kDraftHead2Threads) {
            draft_head2_push(l[v], v, bv, bi, bs, n_vocab);
        }
        const float4* l4 = reinterpret_cast<const float4*>(l);
        const int v4_hi = hi4 >> 2;
        for (int v4 = (lo4 >> 2) + (int) threadIdx.x; v4 < v4_hi; v4 += kDraftHead2Threads) {
            const float4 q = __ldg(l4 + v4);
            const int32_t base = v4 << 2;
            draft_head2_push(q.x, base, bv, bi, bs, n_vocab);
            draft_head2_push(q.y, base + 1, bv, bi, bs, n_vocab);
            draft_head2_push(q.z, base + 2, bv, bi, bs, n_vocab);
            draft_head2_push(q.w, base + 3, bv, bi, bs, n_vocab);
        }
        for (int v = hi4 + (int) threadIdx.x; v < hi; v += kDraftHead2Threads) {
            draft_head2_push(l[v], v, bv, bi, bs, n_vocab);
        }
    } else {
        for (int v = lo + (int) threadIdx.x; v < hi; v += kDraftHead2Threads) {
            draft_head2_push(l[v], v, bv, bi, bs, n_vocab);
        }
    }

    draft_head2_warp_reduce<16>(bv, bi, bs, n_vocab);
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    if (lane == 0) {
        sm[warp] = bv;
        si[warp] = bi;
        ss[warp] = bs;
    }
    STRATA_HIP_LDS_BARRIER();

    if (warp == 0) {
        if (lane < kWarps) {
            bv = sm[lane];
            bi = si[lane];
            bs = ss[lane];
        } else {
            bv = __int_as_float(0xff800000);
            bi = n_vocab;
            bs = 0.0f;
        }
        draft_head2_warp_reduce<kWarps / 2>(bv, bi, bs, n_vocab);
        if (lane == 0) {
            rows[row].max_val[b] = bv;
            rows[row].max_idx[b] = bi;
            rows[row].sum_exp[b] = bs;
        }
    }
}

__global__ void STRATA_VK_LAUNCH_BOUNDS(32, 4)
draft_head2_pass2_kernel(const DraftHead2Row* __restrict__ rows, int n_blocks, int n_vocab,
                         const int32_t* __restrict__ dvocab, int32_t* __restrict__ out_ids,
                         float* __restrict__ out_probs) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    const DraftHead2Row& r = rows[row];

    float bv = __int_as_float(0xff800000);
    int32_t bi = n_vocab;
    float bs = 0.0f;

    for (int b = lane; b < n_blocks; b += 32) {
        draft_head2_combine(bv, bi, bs, r.max_val[b], r.max_idx[b], r.sum_exp[b], n_vocab);
    }

    draft_head2_warp_reduce<16>(bv, bi, bs, n_vocab);

    if (lane == 0) {
        const int32_t idx = bi < n_vocab ? bi : 0;
        out_ids[row] = dvocab != nullptr ? dvocab[idx] : idx;
        if (out_probs != nullptr) {
            out_probs[row] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
}

}  // namespace

uint64_t argmax_rows_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(ArgRow); }

void argmax_rows_val_idx(const float* logits, int n_rows, int n, int idx_offset, void* scratch, float* out_val,
                         int32_t* out_idx, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int nb = std::min(kArgMaxBlocks, std::max(1, (n + 4095) / 4096));
    const int per_block = (n + nb - 1) / nb;
    cudaStream_t st = (cudaStream_t) stream;
    if (vk_shelf_spec_opt_enabled()) {
        argmax_rows_pass1_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, st>>>(
            logits, n, per_block, (ArgRow*) scratch);
        check("argmax_rows_pass1");
        argmax_rows_pass2_kernel<<<(unsigned) n_rows, 32, 0, st>>>(
            (const ArgRow*) scratch, nb, n, idx_offset, out_val, out_idx);
        check("argmax_rows_pass2");
        return;
    }
    argmax_rows_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, st>>>(
        logits, n, per_block, idx_offset, (ArgRow*) scratch, out_val, out_idx);
    check("argmax_rows_val_idx");
}

void argmax_rows(const float* logits, int n_rows, int n, void* scratch, int32_t* out, void* stream) {
    argmax_rows_val_idx(logits, n_rows, n, 0, scratch, nullptr, out, stream);
}

#if defined(STRATA_USE_HIP)
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
inline bool is_rdna3_or_gfx12_head_device();
#endif
bool try_guarded_argmax_rows(const float* logits, int n_rows, int n, void* scratch,
                             int32_t* out, uint32_t* flags, void* stream) {
    static_assert(kNonfiniteBlocks == guarded_head::stripes);
    static_assert(kArgMaxBlocks >= guarded_head::stripes * guarded_head::max_parts);
    static_assert(kArgThreads >= kArgMaxBlocks);
    const auto layout = guarded_head::plan(n);
    if (!layout.parts || !flags || !out || !scratch || !logits || n_rows <= 0)
        return false;
    const int env = env_tristate("STRATA_VERIFY_FUSED_GUARD");
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const bool enabled = env >= 0 ? (env != 0) : is_rdna3_or_gfx12_head_device();
#else
    const bool enabled = env > 0;
#endif
    if (!enabled)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (vk_shelf_spec_opt_enabled()) {
        const int nb = layout.blocks();
        guarded_argmax_pass1_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kArgThreads, 0, st>>>(
            logits, n, layout.span, (ArgRow*) scratch);
        check("guarded_argmax_pass1");
        guarded_argmax_pass2_kernel<<<(unsigned) n_rows, 128, 0, st>>>(
            (const ArgRow*) scratch, nb, n, out, flags);
        check("guarded_argmax_pass2");
        return true;
    }
    guarded_argmax_rows_kernel<<<dim3((unsigned) layout.blocks(), (unsigned) n_rows), kArgThreads, 0,
                                 st>>>(logits, n, layout.span, (ArgRow*) scratch, out, flags);
    check("guarded_argmax_rows");
    return true;
}
#endif

void argmax_merge_halves(const float* v0, const int32_t* i0, const float* v1, const int32_t* i1, int n_rows,
                         int32_t* out, void* stream) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows + 255) / 256;
    argmax_merge_halves_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(
        v0, i0, v1, i1, n_rows, out);
    check("argmax_merge_halves");
}

uint64_t row_top_prob_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(TopRow); }

void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void* scratch,
                        void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    cudaStream_t st = (cudaStream_t) stream;
    if (vk_shelf_spec_opt_enabled()) {
        row_top_prob_pass1_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, st>>>(
            logits, n_vocab, ids, (TopRow*) scratch);
        check("row_top_prob_pass1");
        row_top_prob_pass2_kernel<false><<<(unsigned) n_rows, 32, 0, st>>>(
            (const TopRow*) scratch, n_vocab, ids, probs, nullptr);
        check("row_top_prob_pass2");
        return;
    }
    row_top_prob_split_kernel<false><<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, st>>>(
        logits, n_vocab, ids, probs, (TopRow*) scratch, nullptr);
    check("row_top_prob_split");
}

uint64_t draft_head2_scratch_bytes(int n_rows) { return (uint64_t) n_rows * sizeof(DraftHead2Row); }

void draft_head2_argmax_prob(const float* logits, int n_rows, int n_vocab, const int32_t* dvocab, void* scratch,
                             int32_t* out_ids, float* out_probs, void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    const int nb = std::min(kDraftHead2MaxBlocks, std::max(1, (n_vocab + 1023) / 1024));
    const int per_block = (n_vocab + nb - 1) / nb;
    cudaStream_t st = (cudaStream_t) stream;
    draft_head2_pass1_kernel<<<dim3((unsigned) nb, (unsigned) n_rows), kDraftHead2Threads, 0, st>>>(
        logits, n_vocab, per_block, (DraftHead2Row*) scratch);
    check("draft_head2_pass1");
    draft_head2_pass2_kernel<<<(unsigned) n_rows, 32, 0, st>>>(
        (const DraftHead2Row*) scratch, nb, n_vocab, dvocab, out_ids, out_probs);
    check("draft_head2_pass2");
}
#else
#if defined(STRATA_USE_HIP)
bool try_guarded_argmax_rows(const float*, int, int, void*, int32_t*, uint32_t*, void*) { return false; }
#endif
uint64_t argmax_rows_scratch_bytes(int) { return 0; }
void argmax_rows(const float*, int, int, void*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows: not built for this backend\n");
    std::exit(1);
}
void argmax_rows_val_idx(const float*, int, int, int, void*, float*, int32_t*, void*) {
    std::fprintf(stderr, "argmax_rows_val_idx: not built for this backend\n");
    std::exit(1);
}
void argmax_merge_halves(const float*, const int32_t*, const float*, const int32_t*, int, int32_t*, void*) {
    std::fprintf(stderr, "argmax_merge_halves: not built for this backend\n");
    std::exit(1);
}
uint64_t row_top_prob_scratch_bytes(int) { return 0; }
void row_top_prob_split(const float* logits, int n_rows, int n_vocab, const int32_t* ids, float* probs, void*,
                        void* stream) {
    row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
}
uint64_t draft_head2_scratch_bytes(int) { return 0; }
void draft_head2_argmax_prob(const float*, int, int, const int32_t*, void*, int32_t*, float*, void*) {
    std::fprintf(stderr, "draft_head2_argmax_prob: not built for this backend\n");
    std::exit(1);
}
#endif

void draft_top_prob(const float* logits, int n_rows, int n_vocab, int32_t* ids, const int32_t* dvocab,
                    float* probs, void* scratch, void* stream) {
    if (n_rows <= 0 || n_vocab <= 0) return;
    const bool split = multi_block_head_ops();
#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    if (split && dvocab) {
        cudaStream_t st = (cudaStream_t) stream;
        if (vk_shelf_spec_opt_enabled()) {
            row_top_prob_pass1_kernel<<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0, st>>>(
                logits, n_vocab, ids, (TopRow*) scratch);
            check("draft_top_prob_pass1");
            row_top_prob_pass2_kernel<true><<<(unsigned) n_rows, 32, 0, st>>>(
                (const TopRow*) scratch, n_vocab, ids, probs, dvocab);
            check("draft_top_prob_pass2");
            return;
        }
        row_top_prob_split_kernel<true><<<dim3(kTopBlocks, (unsigned) n_rows), 1024 / kTopBlocks, 0,
                                          st>>>(logits, n_vocab, ids, probs, (TopRow*) scratch, dvocab);
        check("draft_top_prob");
        return;
    }
#endif
    if (split) row_top_prob_split(logits, n_rows, n_vocab, ids, probs, scratch, stream);
    else row_top_prob(logits, n_rows, n_vocab, ids, probs, stream);
    if (dvocab) map_ids(ids, dvocab, n_rows, stream);
}

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2) logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    if (((reinterpret_cast<uintptr_t>(l) & 15u) == 0u) && ((hi - lo) >= 4)) {
        const int lo4 = (lo + 3) & ~3;
        const int hi4 = hi & ~3;
        for (int v = lo + (int) threadIdx.x; v < lo4; v += (int) blockDim.x)
            bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
        const uint4* u4 = reinterpret_cast<const uint4*>(l);
        for (int v4 = (lo4 >> 2) + (int) threadIdx.x; v4 < (hi4 >> 2); v4 += (int) blockDim.x) {
            const uint4 q = __ldg(u4 + v4);
            bad |= ((q.x & 0x7f800000u) == 0x7f800000u) | ((q.y & 0x7f800000u) == 0x7f800000u) |
                   ((q.z & 0x7f800000u) == 0x7f800000u) | ((q.w & 0x7f800000u) == 0x7f800000u);
        }
        for (int v = hi4 + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
            bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    } else {
        for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
            bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    }
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[(size_t) row * kNonfiniteBlocks + (size_t) b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {
__global__ void __launch_bounds__(256) or_u32_rows_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] |= src[i];
}
}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    or_u32_rows_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("or_u32_rows");
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
inline bool is_rdna3_or_gfx12_head_device() {
    static std::atomic<int> arch[64]{};   // 0 unknown, 1 gfx11/gfx12 (RDNA3/RDNA4 Wave32), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int st = arch[dev].load(std::memory_order_acquire);
    if (st == 0) {
        cudaDeviceProp p{};
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
                        (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) ||
                         strata::kernels::gfx_arch_is_discrete_rdna3(p.gcnArchName));
        st = ok ? 1 : 2;
        arch[dev].store(st, std::memory_order_release);
    }
    return st == 1;
}
#endif

bool multi_block_head_ops() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const int env = env_tristate("STRATA_MULTI_BLOCK_ARGMAX");
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return is_rdna3_or_gfx12_head_device();
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    const int env = env_tristate("STRATA_ARGMAX_ROWS");
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    return is_rdna3_or_gfx12_head_device() && multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with STRATA_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static std::atomic<int> cc_major[64]{};   // 0 unknown, >0 cached compute capability major, -1 error
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int major = cc_major[dev].load(std::memory_order_acquire);
    if (major == 0) {
        int m = 0;
        major = (cudaDeviceGetAttribute(&m, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && m > 0) ? m : -1;
        cc_major[dev].store(major, std::memory_order_release);
    }
    bool want = (major == 8);
    if (major == 7) {   // STRATA_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
        const char* e = std::getenv("STRATA_ARGMAX_ROWS_SM70");
        want = e != nullptr && std::atoi(e) != 0;
    }
    return want && multi_block_head_ops();
#endif
#endif
}


namespace {

template <bool IsF16>
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2)
lm_head_lora_proj_a_kernel(const float* __restrict__ mixed, const void* __restrict__ a_ptr,
                           float* __restrict__ z, int rank, int n_embd) {
    const int r = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const float* x = mixed + (size_t) t * (size_t) n_embd;
    float acc = 0.0f;
    if constexpr (IsF16) {
        const __half* a = reinterpret_cast<const __half*>(a_ptr) + (size_t) r * (size_t) n_embd;
        for (int d = (int) threadIdx.x; d < n_embd; d += 256) {
            acc = fmaf(vk_nt_load_half_f32(a + d), x[d], acc);
        }
    } else {
        const float* a = reinterpret_cast<const float*>(a_ptr) + (size_t) r * (size_t) n_embd;
        for (int d = (int) threadIdx.x; d < n_embd; d += 256) {
            acc = fmaf(vk_nt_load(a + d), x[d], acc);
        }
    }
    acc = vk_warp_sum_f32(acc);
    __shared__ __align__(16) float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = acc;
    STRATA_HIP_LDS_BARRIER();
#if !defined(STRATA_HIP_GFX906)
    if (threadIdx.x < 32) {
        float tot = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
        tot = vk_warp_sum_f32(tot);
        if (threadIdx.x == 0) z[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
#else
    if (threadIdx.x == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += smem[w];
        z[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
#endif
}

template <bool IsF16>
__global__ void STRATA_VK_LAUNCH_BOUNDS(256, 2)
lm_head_lora_proj_b_kernel(float* __restrict__ logits, const void* __restrict__ b_ptr,
                           const float* __restrict__ z, int rank, int n_vocab, float eff_scale) {
    extern __shared__ __align__(16) float s_z[];
    const int t = (int) blockIdx.y;
    const float* zt = z + (size_t) t * (size_t) rank;
    for (int r = (int) threadIdx.x; r < rank; r += 256) {
        s_z[r] = zt[r];
    }
    STRATA_HIP_LDS_BARRIER();
    const int v = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (v >= n_vocab) return;
    float acc = 0.0f;
    if constexpr (IsF16) {
        const __half* b = reinterpret_cast<const __half*>(b_ptr) + (size_t) v * (size_t) rank;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(vk_nt_load_half_f32(b + r), s_z[r], acc);
        }
    } else {
        const float* b = reinterpret_cast<const float*>(b_ptr) + (size_t) v * (size_t) rank;
        for (int r = 0; r < rank; ++r) {
            acc = fmaf(vk_nt_load(b + r), s_z[r], acc);
        }
    }
    logits[(size_t) t * (size_t) n_vocab + (size_t) v] = fmaf(eff_scale, acc, logits[(size_t) t * (size_t) n_vocab + (size_t) v]);
}

}  // namespace

void lm_head_lora_apply_gpu(const float* d_mixed, float* d_logits, const void* d_a, const void* d_b,
                            float* d_z, int T, int rank, int n_embd, int n_vocab, float eff_scale,
                            bool is_f16, void* stream) {
    if (T <= 0 || rank <= 0 || n_embd <= 0 || n_vocab <= 0) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const dim3 grid_a((unsigned) rank, (unsigned) T);
    const dim3 grid_b((unsigned) ((n_vocab + 255) / 256), (unsigned) T);
    const size_t shmem_b = (size_t) rank * sizeof(float);
    if (is_f16) {
        lm_head_lora_proj_a_kernel<true><<<grid_a, 256, 0, cs>>>(d_mixed, d_a, d_z, rank, n_embd);
        check("lm_head_lora_proj_a");
        lm_head_lora_proj_b_kernel<true><<<grid_b, 256, shmem_b, cs>>>(d_logits, d_b, d_z, rank, n_vocab, eff_scale);
        check("lm_head_lora_proj_b");
    } else {
        lm_head_lora_proj_a_kernel<false><<<grid_a, 256, 0, cs>>>(d_mixed, d_a, d_z, rank, n_embd);
        check("lm_head_lora_proj_a");
        lm_head_lora_proj_b_kernel<false><<<grid_b, 256, shmem_b, cs>>>(d_logits, d_b, d_z, rank, n_vocab, eff_scale);
        check("lm_head_lora_proj_b");
    }
}

