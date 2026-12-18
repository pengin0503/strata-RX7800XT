// engine/src/inkling2/hip/ink_hip_kvq_ops.hip.h - kvq Stage 2 HIP kernel set
// MIT License - Copyright (c) 2026 Strata contributors
//
// Kernels for the two-tier KV port (Steps 2.2-2.5).  Included only by
// ink_hip_backend.hip.cpp behind `STRATA_INK_KVQ=1` + `STRATA_INK_KVQ_STAGE>=2`;
// with the gate unset nothing in this file is launched, allocates or logs.
//
// Arithmetic contract (docs/research/kvq-stage2-results.md §3 enumerates every
// divergence from the Stage 0 tool / host reference `ink_kvq_codec.h`):
//   * code cubes are per (visit, kv_head, 8,192-row chunk) and store the K
//     code (2 bit/dim = 32 B/row) then the V code (1 bit/dim = 16 B/row),
//     48 B/row/head = 3,072 B/token over the 8 global visits;
//   * f16 tables are the residency format (fwd for encode, mt = step-folded
//     inverse for the query transform and the per-chunk V inverse);
//   * the coarse pass multiplies CODE rows by the pre-transformed query
//     (F^-T q with step folded, WMMA f16) and accumulates V in code units;
//     one inverse matvec per (chunk, query) folds the chunk accumulator back,
//     which is the reference's "no per-row inverse" property;
//   * partial sums are written per (chunk, query) and merged by k_kvq_merge in
//     a FIXED order (chunk index ascending, then the precise partial), never by
//     atomics;
//   * resident rows are masked out of the coarse pass with the resmap, so a
//     row is computed exactly once.
#pragma once

#include "ink_hip_common.hip.h"
#include "../ink_kvq_codec.h"

namespace strata::inkling2::hip {
namespace kvq2dev {

// ---- residency geometry (must match engine/src/inkling2/ink_kvq_two_tier.h)
constexpr int kChunkRows = 8192;
constexpr int kTailRows = 8192;
constexpr int kSinkRows = 4;
constexpr int kResidentSlots = 4096;
constexpr int kCandidateCap = 1024;
constexpr int kHeadDim = 128;
constexpr int kKvDim = 1024;                   // n_kv * head_dim (Inkling-2 Mini)
constexpr int kCodeRowBytes = 48;              // K 32 + V 16
constexpr int kResidentRowBytes = 272;         // 2*128 codes + 2 f32 scales + 8 pad
constexpr int kResmapWords = kChunkRows / 32;  // 256 u32 = 8,192 bits
constexpr int kPartialStride = 130;            // o[128] + max + sum
// Device table layout (66,176 B, 64-byte aligned): fwd[128*128] f16 (fwd[c][i]),
// mt[128*128] f16 (mt[i][c] = step[c]*F^-1[c][i]), step[128] f16, mu[128] f16,
// bits[128] u8.
constexpr size_t kTableFwdBytes = static_cast<size_t>(kHeadDim) * kHeadDim * 2;
constexpr size_t kTableMtOff = kTableFwdBytes;
constexpr size_t kTableStepOff = kTableMtOff + static_cast<size_t>(kHeadDim) * kHeadDim * 2;
constexpr size_t kTableMuOff = kTableStepOff + kHeadDim * 2;
constexpr size_t kTableBitsOff = kTableMuOff + kHeadDim * 2;
constexpr size_t kTableOffsetsOff = kTableBitsOff + kHeadDim;
constexpr size_t kTableBytes = kTableOffsetsOff + kHeadDim * sizeof(uint16_t);
static_assert(kTableBytes == ::kvq::kTableBytes, "host/device table layout must agree");
static_assert(kTableBytes % 64 == 0, "table stride must stay aligned");
// Two tables per (visit, kv_head, chunk): the K table (encode + query
// transform) first, then the V table (encode + per-chunk inverse).
constexpr size_t kTableStride = 2 * kTableBytes;

__device__ __forceinline__ const half_t* table_fwd(const uint8_t* t) {
    return reinterpret_cast<const half_t*>(t);
}
__device__ __forceinline__ const half_t* table_mt(const uint8_t* t) {
    return reinterpret_cast<const half_t*>(t + kTableMtOff);
}
__device__ __forceinline__ const half_t* table_step(const uint8_t* t) {
    return reinterpret_cast<const half_t*>(t + kTableStepOff);
}
__device__ __forceinline__ const half_t* table_mu(const uint8_t* t) {
    return reinterpret_cast<const half_t*>(t + kTableMuOff);
}
__device__ __forceinline__ const uint8_t* table_bits(const uint8_t* t) { return t + kTableBitsOff; }
__device__ __forceinline__ const uint16_t* table_offsets(const uint8_t* t) {
    return reinterpret_cast<const uint16_t*>(t + kTableOffsetsOff);
}

// Extract one signed code dimension from a packed row.  The water-filling bit
// allocation is per dimension, so the packed row MUST be read through the
// table's bits[]/offsets[] (a fixed 2-bit or 1-bit layout would be wrong).
__device__ __forceinline__ int code_at(const uint8_t* row, const uint8_t* bits, const uint16_t* offs, int c) {
    const int b = bits[c];
    if (b == 0) return 0;
    const int off = offs[c];
    int v = 0;
    for (int k = 0; k < b; ++k) v |= ((row[(off + k) >> 3] >> ((off + k) & 7)) & 1) << k;
    return v - (1 << (b - 1));
}
__device__ __forceinline__ int code_bits(const uint8_t* bits, int c) { return bits[c]; }

// =====================================================================================
// 2.2 statistics: qacc (K metric) and gacc (V metric gate sum)
// One block per kv head, rows ascending, double accumulation: reproducible
// (no atomics, no cross-block accumulation) so a refit sees the same statistics
// regardless of scheduling.
// =====================================================================================
__global__ void __launch_bounds__(128) k_kvq_qacc(
    const float* __restrict__ Q,     // [rows, n_q_heads, 128]
    const int32_t* __restrict__ pos, // [rows]
    double* __restrict__ acc,        // [ring][n_kv][128*128]
    int rows, int n_q_heads, int n_kv, int chunk_rows, int ring) {
    const int kh = blockIdx.x;
    const int tid = threadIdx.x;
    if (kh >= n_kv) return;
    const int rep = n_q_heads / n_kv;
    const int n = kHeadDim;
    __shared__ alignas(16) float s_q[128];
    for (int r = 0; r < rows; ++r) {
        const int chunk = pos[r] / chunk_rows;
        const int slot = chunk & (ring - 1);
        double* a = acc + (static_cast<size_t>(slot) * n_kv + kh) * n * n;
        for (int g = 0; g < rep; ++g) {
            const float* q = Q + (static_cast<size_t>(r) * n_q_heads + kh * rep + g) * n;
            if (tid < n) s_q[tid] = q[tid];
            __syncthreads();
            const float qi = s_q[tid];
            for (int j = tid; j < n; ++j) {
                const double d = static_cast<double>(qi) * s_q[j];
                a[tid * n + j] += d;
                if (j != tid) a[j * n + tid] += d;
            }
            __syncthreads();
        }
    }
}

// gate_attn is the PRE-sigmoid gate; gacc accumulates sigmoid(gate), so the V
// metric is o_proj columns x mean sigmoid(gate), as the Stage 0 tool defines it.
__global__ void __launch_bounds__(256) k_kvq_gacc(
    const float* __restrict__ gate,  // [rows, q_dim]
    const int32_t* __restrict__ pos, // [rows]
    double* __restrict__ gacc,       // [ring][q_dim]
    int rows, int q_dim, int chunk_rows, int ring) {
    const int tid = threadIdx.x;
    for (int r = 0; r < rows; ++r) {
        const int chunk = pos[r] / chunk_rows;
        const int slot = chunk & (ring - 1);
        double* g = gacc + static_cast<size_t>(slot) * q_dim;
        const float* src = gate + static_cast<size_t>(r) * q_dim;
        for (int e = tid; e < q_dim; e += 256) {
            g[e] += 1.0 / (1.0 + exp(-static_cast<double>(src[e])));
        }
    }
}

// =====================================================================================
// 2.3 fit: exact-row covariance + mean (host eigensolver), o_proj x gate V metric
// =====================================================================================
// One block per kv head; rows come from the pinned store's chunk planes through
// the mapped device pointer (the exact 8-bit codes + exact fp32 row scales).
__global__ void __launch_bounds__(128) k_kvq_kcov(
    const uint8_t* __restrict__ k_codes,  // [chunk_rows][1024]
    const float* __restrict__ k_scales,   // [chunk_rows]
    int nrows, int kh, double* __restrict__ cov, double* __restrict__ mean) {
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    __shared__ alignas(16) float s_row[128];
    double* c = cov + static_cast<size_t>(kh) * n * n;
    double* mean_kh = mean + static_cast<size_t>(kh) * n;
    mean_kh[tid] = 0.0;
    for (int j = 0; j < n; ++j) c[tid * n + j] = 0.0;
    __syncthreads();
    for (int r = 0; r < nrows; ++r) {
        const float scale = k_scales[r];
        const uint8_t* src = k_codes + static_cast<size_t>(r) * kKvDim + kh * n;
        if (tid < n) s_row[tid] = e4m3fn_to_f32(src[tid]) * scale;
        __syncthreads();
        const double vi = s_row[tid];
        mean_kh[tid] += vi;
        for (int j = tid; j < n; ++j) {
            const double d = vi * s_row[j];
            c[tid * n + j] += d;
            if (j != tid) c[j * n + tid] += d;
        }
        __syncthreads();
    }
    for (int i = tid; i < n; i += 128) mean_kh[i] /= static_cast<double>(nrows);
}

// b[d][c] = sum over the G query heads of the kv group wo[d][qh*128+c]*gbar[qh*128+c];
// metric[c][c2] = sum_d b[d][c]*b[d][c2]  (the Stage 0 tool's build_v_metric).
__global__ void __launch_bounds__(128) k_kvq_vmetric(
    const float* __restrict__ wo,    // [hidden][q_dim], o_proj as [hidden][q_dim]
    const double* __restrict__ gacc, // [q_dim] sum of sigmoid(gate) over the chunk rows
    int hidden, int n_q_heads, int n_kv, int kh, int nrows, double* __restrict__ metric) {
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    const int q_dim = n_q_heads * n;
    __shared__ alignas(16) double s_b[128];
    double* m = metric + static_cast<size_t>(kh) * n * n;
    for (int i = tid; i < n; i += 128)
        for (int j = 0; j < n; ++j) m[i * n + j] = 0.0;
    __syncthreads();
    for (int d = 0; d < hidden; ++d) {
        const float* wr = wo + static_cast<size_t>(d) * q_dim;
        double b = 0.0;
        for (int g = 0; g < rep; ++g) {
            const int j = (kh * rep + g) * n + tid;
            b += static_cast<double>(wr[j]) * (gacc[j] / static_cast<double>(nrows));
        }
        s_b[tid] = b;
        __syncthreads();
        const double bi = s_b[tid];
        for (int j = tid; j < n; ++j) {
            const double v = bi * s_b[j];
            m[tid * n + j] += v;
            if (j != tid) m[j * n + tid] += v;
        }
        __syncthreads();
    }
}

// Encode + bit-pack ONE plane (K or V) of one chunk of one kv head into the
// VRAM residency.  y = (x - mu) @ fwd, mid-rise quantise, then the codec's
// per-row LSB-first pack.  Block 128: one thread per code dimension; the
// packing is a serial 128-coordinate walk per row (fit time only).
__global__ void __launch_bounds__(128) k_kvq_pack(
    const uint8_t* __restrict__ codes,   // [chunk_rows][1024] exact 8-bit plane
    const float* __restrict__ scales,    // [chunk_rows] exact fp32 row scales
    int nrows, int kh, const uint8_t* __restrict__ table, uint8_t* __restrict__ packed) {
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    __shared__ alignas(16) half_t s_fwd[128 * 128];  // fwd[c][i], f16 table rows
    __shared__ alignas(16) float s_mu[128];
    __shared__ alignas(16) float s_step[128];
    __shared__ alignas(16) uint8_t s_bits[128];
    __shared__ alignas(16) int s_bit_off[129];
    __shared__ alignas(16) float s_x[128];
    __shared__ alignas(16) int8_t s_code[128];
    const half_t* fwd = table_fwd(table);
    const half_t* mu = table_mu(table);
    const half_t* step = table_step(table);
    const uint8_t* bits = table_bits(table);
    for (int idx = tid; idx < n * n; idx += 128) s_fwd[idx] = fwd[idx];
    s_mu[tid] = static_cast<float>(mu[tid]);
    s_step[tid] = static_cast<float>(step[tid]);
    s_bits[tid] = bits[tid];
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int c = 0; c < n; ++c) {
            s_bit_off[c] = acc;
            acc += s_bits[c];
        }
        s_bit_off[n] = acc;
    }
    __syncthreads();
    const int rows_bytes = s_bit_off[n] / 8;  // K 32 B (2 bit), V 16 B (1 bit)
    for (int r = 0; r < nrows; ++r) {
        const uint8_t* src = codes + static_cast<size_t>(r) * kKvDim + kh * n;
        const float scale = scales[r];
        s_x[tid] = e4m3fn_to_f32(src[tid]) * scale - s_mu[tid];
        __syncthreads();
        float y = 0.0f;
        const half_t* frow = &s_fwd[tid * n];
        for (int i = 0; i < n; ++i) y += static_cast<float>(frow[i]) * s_x[i];
        const int b = s_bits[tid];
        if (b == 0) {
            s_code[tid] = 0;
        } else {
            const float half_range = static_cast<float>(1 << (b - 1));
            const float q = floorf(y / s_step[tid]);
            s_code[tid] = static_cast<int8_t>(fminf(fmaxf(q, -half_range), half_range - 1.0f));
        }
        __syncthreads();
        if (tid == 0) {
            uint8_t* dst = packed + static_cast<size_t>(r) * rows_bytes;
            for (int k = 0; k < rows_bytes; ++k) dst[k] = 0;
            for (int c = 0; c < n; ++c) {
                const int bb = s_bits[c];
                if (bb == 0) continue;
                const int v = static_cast<int>(s_code[c]) + (1 << (bb - 1));
                int bit = s_bit_off[c];
                for (int k = 0; k < bb; ++k) {
                    if (v & (1 << k)) dst[bit >> 3] |= static_cast<uint8_t>(1u << (bit & 7));
                    ++bit;
                }
            }
        }
        __syncthreads();
    }
}

// =====================================================================================
// 2.4 decode: prep / candidates / gather / resmap / coarse / precise / merge
// =====================================================================================
// Query-side pre-transform per (chunk, kv head): qt[c] = qscale *
// sum_i mt[i][c] * q[i], offset = 0.5*sum_c qt[c], qmu = qscale * q . mu.
// Grid (n_chunks, n_kv), block 128 (one thread per code dimension).
__global__ void __launch_bounds__(128) k_kvq_prep_q(
    const float* __restrict__ Q,          // [n_q_heads][128], this token
    const uint8_t* __restrict__ tables,   // [visit][chunk][n_kv] tables
    half_t* __restrict__ qt,              // [visit][chunk][n_kv][16][128], queries 0..G-1 used
    float* __restrict__ meta,             // [visit][chunk][n_kv][G][2] = {qmu, offset}
    int visit, int n_chunks_max, int n_kv, int n_q_heads, float qscale) {
    const int chunk = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    const uint8_t* tbl = tables + ((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kTableStride;
    __shared__ alignas(16) half_t s_mt[128 * 132];
    __shared__ alignas(16) float s_mu[128];
    const half_t* mt = table_mt(tbl);
    const half_t* mu = table_mu(tbl);
    for (int idx = tid; idx < n * n; idx += 128) {
        const int i = idx / n, c = idx % n;
        s_mt[i * 132 + c] = mt[idx];
    }
    s_mu[tid] = static_cast<float>(mu[tid]);
    __syncthreads();
    half_t* qtd = qt + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * n;
    float* md = meta + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * 2;
    __shared__ float s_off[16], s_qmu[16];
    for (int g = 0; g < rep; ++g) {
        const float* q = Q + static_cast<size_t>(kh * rep + g) * n;
        float s = 0.0f;
        for (int i = 0; i < n; ++i) s += static_cast<float>(s_mt[i * 132 + tid]) * q[i];
        qtd[g * n + tid] = static_cast<half_t>(s * qscale);
        float qm = 0.0f;
        for (int i = 0; i < n; ++i) qm += s_mu[i] * q[i];
        __syncthreads();
        // offset needs the full qt row of this query: thread 0 sums it after a sync.
        if (tid == 0) {
            float off = 0.0f;
            for (int c = 0; c < n; ++c) off += static_cast<float>(qtd[g * n + c]);
            s_off[g] = 0.5f * off;
            s_qmu[g] = qm * qscale;
        }
        __syncthreads();
        if (tid == 0) {
            md[g * 2 + 0] = s_qmu[g];
            md[g * 2 + 1] = s_off[g];
        }
        __syncthreads();
    }
}

// Per (visit, kv_head, chunk) code-domain top-quota selection.
// Each thread keeps its top 4 over a 32-row stripe (256 threads); the 1,024
// candidates are bitonic-sorted by (score desc, row asc) in shared memory and
// the first `quota` are emitted.  Deterministic: fixed stripe order, fixed
// comparator, no atomics.  Design note: a stripe holding 5+ of the true top
// quota can push a row out; with 32-row stripes the expected miss vs the exact
// top-quota is < 1 row (reported as a design margin, not a guarantee).
__device__ __forceinline__ bool cand_less(float sa, int ra, float sb, int rb) {
    return (sa > sb) || (sa == sb && ra < rb);
}

__device__ void bitonic_pairs(float* s, int* r, int n) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool ascending = ((i & k) == 0);
                    const bool swap = ascending ? cand_less(s[ixj], r[ixj], s[i], r[i])
                                                : cand_less(s[i], r[i], s[ixj], r[ixj]);
                    if (swap) {
                        const float ts = s[i];
                        const int tr = r[i];
                        s[i] = s[ixj];
                        r[i] = r[ixj];
                        s[ixj] = ts;
                        r[ixj] = tr;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) k_kvq_candidates(
    const uint8_t* __restrict__ codes,  // [visit][chunk][n_kv][8192][48]
    const uint8_t* __restrict__ tables, // [visit][chunk][n_kv][kTableStride]
    const half_t* __restrict__ qt,      // [visit][chunk][n_kv][16][128]
    const float* __restrict__ meta,     // [visit][chunk][n_kv][G][2]
    int visit, int chunk, int n_chunks_max, int n_kv, int n_q_heads, int nrows,
    int quota, int32_t* __restrict__ cand_rows, float* __restrict__ cand_scores) {
    const int kh = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    (void)n_kv;  // kept in the signature for the other decode kernels' shape
    __shared__ alignas(16) float s_qt[4][128];
    __shared__ alignas(16) float s_meta[16];
    __shared__ alignas(16) float s_score[1024];
    __shared__ alignas(16) int s_row[1024];
    const half_t* qd = qt + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * n;
    const float* md = meta + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * 2;
    for (int g = 0; g < rep; ++g) {
        for (int c = tid; c < n; c += 256) s_qt[g][c] = static_cast<float>(qd[g * n + c]);
        if (tid < 2) s_meta[g * 2 + tid] = md[g * 2 + tid];
    }
    __syncthreads();
    const uint8_t* base = codes + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kChunkRows) * kCodeRowBytes;
    const uint8_t* ktab =
        tables + ((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kTableStride;
    const uint8_t* kbits = table_bits(ktab);
    const uint16_t* koffs = table_offsets(ktab);
    // Top 4 per thread over rows tid, tid+256, ...
    float bs[4];
    int br[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        bs[i] = -1e30f;
        br[i] = -1;
    }
    for (int row = tid; row < nrows; row += 256) {
        const uint8_t* coderow = base + static_cast<size_t>(row) * kCodeRowBytes;
        float best = -1e30f;
        for (int g = 0; g < rep; ++g) {
            // Per-dimension bit widths (the allocation is not uniform).
            float acc = 0.0f;
            for (int c = 0; c < n; ++c) {
                if (kbits[c] == 0) continue;  // qt[c] is 0 for a constant dim
                acc += static_cast<float>(code_at(coderow, kbits, koffs, c)) * s_qt[g][c];
            }
            const float sc = acc + s_meta[g * 2 + 0] + s_meta[g * 2 + 1];
            best = fmaxf(best, sc);
        }
        // insert into the thread's top 4 (descending, row ascending on ties)
        if (cand_less(best, row, bs[3], br[3])) {
            int p = 3;
            while (p > 0 && cand_less(best, row, bs[p - 1], br[p - 1])) {
                bs[p] = bs[p - 1];
                br[p] = br[p - 1];
                --p;
            }
            bs[p] = best;
            br[p] = row;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        s_score[tid * 4 + i] = bs[i];
        s_row[tid * 4 + i] = br[i];
    }
    __syncthreads();
    bitonic_pairs(s_score, s_row, 1024);
    for (int i = tid; i < quota; i += 256) {
        cand_rows[static_cast<size_t>(kh) * kCandidateCap + static_cast<size_t>(chunk) * quota + i] = s_row[i];
        cand_scores[static_cast<size_t>(kh) * kCandidateCap + static_cast<size_t>(chunk) * quota + i] = s_score[i];
    }
}

// Gather missing exact rows from the pinned store (mapped device pointer) into
// the resident exact buffer and publish their positions.  fetch rows/slots are
// the host's deterministic LRU plan.
// `kptrs`/`vptrs`/`ksptrs`/`vsptrs` are this visit's per-chunk plane pointers
// (pinned store chunks are stable after reserve; the host uploads the table
// once), so a fetch list may span chunks without one memcpy per row.
__global__ void __launch_bounds__(128) k_kvq_gather_resident(
    const uint8_t* const* __restrict__ kptrs, const uint8_t* const* __restrict__ vptrs,
    const float* const* __restrict__ ksptrs, const float* const* __restrict__ vsptrs,
    const int32_t* __restrict__ fetch_rows, const int32_t* __restrict__ fetch_slots, int n_fetch,
    int kh, uint8_t* __restrict__ resident, int32_t* __restrict__ resident_pos) {
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    for (int i = tid; i < n_fetch; i += 128) {
        const int row = fetch_rows[i];
        const int slot = fetch_slots[i];
        if (row < 0 || slot < 0) continue;
        const int chunk = row / kChunkRows;
        const int rel = row % kChunkRows;
        uint8_t* dst = resident + static_cast<size_t>(slot) * kResidentRowBytes;
        resident_pos[slot] = row;
        const uint8_t* sk = kptrs[chunk] + static_cast<size_t>(rel) * kKvDim + kh * n;
        const uint8_t* sv = vptrs[chunk] + static_cast<size_t>(rel) * kKvDim + kh * n;
        for (int e = 0; e < n; e += 4) {
            const uint32_t kw = *reinterpret_cast<const uint32_t*>(sk + e);
            const uint32_t vw = *reinterpret_cast<const uint32_t*>(sv + e);
            *reinterpret_cast<uint32_t*>(dst + e) = kw;
            *reinterpret_cast<uint32_t*>(dst + n + e) = vw;
        }
        float* scales = reinterpret_cast<float*>(dst + 2 * n);
        scales[0] = ksptrs[chunk][rel];
        scales[1] = vsptrs[chunk][rel];
    }
}

// ---------------------------------------------------------------------------
// Stage 3: scatter the CPU-worker's staged exact rows into the resident slots.
//
// The worker copied the same 264-byte image k_kvq_gather_resident builds (K
// codes, V codes, exact K scale, exact V scale) into a contiguous staging
// buffer and uploaded it on the copy stream; this kernel writes it to the
// planned slot and publishes the slot's row id, so a row is bit-identical
// whether it arrived by prefetch or by the synchronous gather.
//
// Branchless for unused lanes: every lane of the 1,024-entry window writes its
// 272-byte row image, but lanes past `counts[kh]` write into the per-head
// trash slot, not into residency.  No early return, no divergence on the copy.
// One block per kv head (grid = n_kv), block 128.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(128) k_kvq_scatter_prefetch(
    const uint8_t* __restrict__ stage,   // [n_kv][kCandidateCap][272], head-major
    const int32_t* __restrict__ rows,    // [n_kv][kCandidateCap]
    const int32_t* __restrict__ slots,   // [n_kv][kCandidateCap]
    const int32_t* __restrict__ counts,  // [n_kv]
    uint8_t* __restrict__ resident, int32_t* __restrict__ resident_pos,
    uint8_t* __restrict__ trash,        // [n_kv][272] per-head trash rows
    int32_t* __restrict__ trash_pos) {  // [n_kv]
    const int kh = blockIdx.x;
    const int tid = threadIdx.x;
    const int n = kHeadDim;
    const int cnt = counts[kh];
    // resident/resident_pos are the VISIT's base; one head's slice is
    // kResidentSlots row images / slot ids.
    resident += static_cast<size_t>(kh) * kResidentSlots * kResidentRowBytes;
    resident_pos += static_cast<size_t>(kh) * kResidentSlots;
    trash += static_cast<size_t>(kh) * kResidentRowBytes;
    trash_pos += kh;
    const uint8_t* src_base = stage + static_cast<size_t>(kh) * kCandidateCap * kResidentRowBytes;
    const int32_t* row_base = rows + static_cast<size_t>(kh) * kCandidateCap;
    const int32_t* slot_base = slots + static_cast<size_t>(kh) * kCandidateCap;
    for (int i = tid; i < kCandidateCap; i += 128) {
        const bool live = i < cnt;
        const int32_t slot = live ? slot_base[i] : -1;
        uint8_t* dst = live ? resident + static_cast<size_t>(slot) * kResidentRowBytes : trash;
        int32_t* dst_pos = live ? resident_pos + slot : trash_pos;
        const uint8_t* src = src_base + static_cast<size_t>(i) * kResidentRowBytes;
        for (int e = 0; e < 2 * n; e += 4) {
            *reinterpret_cast<uint32_t*>(dst + e) = *reinterpret_cast<const uint32_t*>(src + e);
        }
        *reinterpret_cast<float*>(dst + 2 * n) = *reinterpret_cast<const float*>(src + 2 * n);
        *(reinterpret_cast<float*>(dst + 2 * n) + 1) =
            *(reinterpret_cast<const float*>(src + 2 * n) + 1);
        *dst_pos = live ? row_base[i] : -1;
    }
}

// Clear (host memset) then set the resmap bits of every resident row.  OR is
// commutative, so block/thread order cannot change the result.
__global__ void __launch_bounds__(256) k_kvq_resmap_set(
    const int32_t* __restrict__ resident_pos,  // [kResidentSlots]
    uint32_t* __restrict__ resmap,             // [n_chunks_max][n_kv][256]
    int n_chunks_max, int n_kv, int kh) {
    const int tid = threadIdx.x;
    for (int slot = tid; slot < kResidentSlots; slot += 256) {
        const int row = resident_pos[slot];
        if (row < 0) continue;
        const int chunk = row / kChunkRows;
        if (chunk >= n_chunks_max) continue;
        const int in_chunk = row % kChunkRows;
        uint32_t* word = resmap + (static_cast<size_t>(chunk) * n_kv + kh) * kResmapWords + (in_chunk >> 5);
        atomicOr(word, 1u << (in_chunk & 31));
    }
}

__device__ __forceinline__ bool resmap_bit(const uint32_t* resmap, int chunk, int n_kv, int kh, int in_chunk) {
    return (resmap[(static_cast<size_t>(chunk) * n_kv + kh) * kResmapWords + (in_chunk >> 5)] >>
            (in_chunk & 31)) & 1u;
}

// Coarse pass: one block per (visit, kv_head, chunk).  WMMA f16 score of the
// K-code rows against the pre-transformed query, then a per-query code-domain
// V accumulator; ONE inverse matvec per (chunk, query) at the end.
// Grid (n_chunks, n_kv), block 128 (4 waves).
__global__ void __launch_bounds__(128) k_kvq_coarse(
    const uint8_t* __restrict__ codes,   // [visit][chunk][n_kv][8192][48]
    const uint8_t* __restrict__ tables,  // [visit][chunk][n_kv] tables
    const half_t* __restrict__ qt,       // [visit][chunk][n_kv][16][128]
    const float* __restrict__ meta,      // [visit][chunk][n_kv][G][2]
    const float* __restrict__ rel_bias,  // [n_q_heads][max_rel] for this token, or null
    int max_rel, int cur_pos, int visit, int chunk, int n_chunks_max, int n_kv, int n_q_heads,
    int nrows, const uint32_t* __restrict__ resmap, float* __restrict__ part) {
#if INK_HAS_WMMA
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    constexpr int LDK = 136;
    const int kh = blockIdx.x;
    // The per-chunk V inverse uses the V table's step-folded mt and mu.
    const uint8_t* tbl =
        tables + ((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kTableStride + kTableBytes;
    const half_t* mt = table_mt(tbl);
    const half_t* mu = table_mu(tbl);
    const uint8_t* vbits = table_bits(tbl);
    const uint16_t* voffs = table_offsets(tbl);
    // LDS: 4 waves x 16 rows x 136 halves (17.4 KB) + query tile (4.35 KB) +
    // scores (0.75 KB) + per-query accumulators (1.5 KB) + mt (33 KB) = ~57 KB.
    __shared__ alignas(16) half_t s_k[4 * 16 * LDK];
    __shared__ alignas(16) half_t s_qt[16 * LDK];
    __shared__ alignas(16) float s_score[4][64];
    __shared__ alignas(16) float s_acc[4][128];
    __shared__ float s_sum[4], s_max[4];
    const float* md = meta + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * 2;
    const half_t* qd = qt + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep) * n;
    for (int idx = tid; idx < 16 * n; idx += 128) {
        const int r = idx / n, c = idx % n;
        s_qt[r * LDK + c] = (r < rep) ? qd[r * n + c] : static_cast<half_t>(0.0f);
    }
    const uint8_t* base = codes + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kChunkRows) * kCodeRowBytes;
    const uint8_t* ktab =
        tables + ((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * kTableStride;
    const uint8_t* kbits = table_bits(ktab);
    const uint16_t* koffs = table_offsets(ktab);
    float omax[4], osum[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        omax[g] = -1e30f;
        osum[g] = 0.0f;
    }
    float oacc[4][4];  // [query][4 dims of this lane]
#pragma unroll
    for (int g = 0; g < 4; ++g)
#pragma unroll
        for (int d = 0; d < 4; ++d) oacc[g][d] = 0.0f;
    const int d0 = lane * 4;
    for (int base_row = 0; base_row < nrows; base_row += 64) {
        const int rows_here = min(64, nrows - base_row);
        // Dequantise 64 K-code rows to f16 (signed codes; the row's per-dim
        // bit widths come from the K table, so the packed layout is honoured).
        for (int idx = tid; idx < 64 * n; idx += 128) {
            const int r = idx / n, c = idx % n;
            const int row = base_row + r;
            s_k[r * LDK + c] =
                (row < base_row + rows_here)
                    ? static_cast<half_t>(code_at(base + static_cast<size_t>(row) * kCodeRowBytes, kbits, koffs, c))
                    : static_cast<half_t>(0.0f);
        }
        __syncthreads();
        fv8 acc = fv8_zero();
        for (int kk = 0; kk < 8; ++kk) {
            const wmma_h_t a = wmma_ld_h(&s_k[(wave * 16 + l16) * LDK + kk * 16], hi);
            const wmma_h_t b = wmma_ld_h(&s_qt[l16 * LDK + kk * 16], hi);
            acc = wmma_f16(a, b, acc);
        }
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int row = wave * 16 + wmma_acc_m(r, lane);
            const int col = wmma_acc_n(r, lane);
            if (col < rep && row < rows_here) s_score[col][wave * 16 + row] = acc[r];
        }
        __syncthreads();
        // Softmax + code-domain V accumulation: one warp per query head.
        if (lane < 32 && wave < rep && wave < 4) {
            const int g = wave;
            const float* rb = rel_bias ? rel_bias + static_cast<size_t>(kh * rep + g) * max_rel : nullptr;
            float mx = omax[g], sm = osum[g];
            float a0 = oacc[g][0], a1 = oacc[g][1], a2 = oacc[g][2], a3 = oacc[g][3];
            for (int rr = 0; rr < rows_here; ++rr) {
                const int in_chunk = base_row + rr;
                const int row = chunk * kChunkRows + in_chunk;
                if (resmap_bit(resmap, chunk, n_kv, kh, in_chunk)) continue;  // resmap disjointness
                float sc = s_score[g][rr] + md[g * 2 + 0] + md[g * 2 + 1];
                if (rb) {
                    const int dist = cur_pos - row;
                    if (dist >= 0 && dist < max_rel) sc += rb[dist];
                }
                const float nm = fmaxf(mx, sc);
                const float alpha = __expf(mx - nm);
                const float beta = __expf(sc - nm);
                const uint8_t* vrow = base + static_cast<size_t>(row - chunk * kChunkRows) * kCodeRowBytes + 32;
                const float v0 = vbits[d0 + 0] ? static_cast<float>(code_at(vrow, vbits, voffs, d0 + 0)) + 0.5f : 0.0f;
                const float v1 = vbits[d0 + 1] ? static_cast<float>(code_at(vrow, vbits, voffs, d0 + 1)) + 0.5f : 0.0f;
                const float v2 = vbits[d0 + 2] ? static_cast<float>(code_at(vrow, vbits, voffs, d0 + 2)) + 0.5f : 0.0f;
                const float v3 = vbits[d0 + 3] ? static_cast<float>(code_at(vrow, vbits, voffs, d0 + 3)) + 0.5f : 0.0f;
                a0 = a0 * alpha + beta * v0;
                a1 = a1 * alpha + beta * v1;
                a2 = a2 * alpha + beta * v2;
                a3 = a3 * alpha + beta * v3;
                sm = sm * alpha + beta;
                mx = nm;
            }
            omax[g] = mx;
            osum[g] = sm;
            oacc[g][0] = a0;
            oacc[g][1] = a1;
            oacc[g][2] = a2;
            oacc[g][3] = a3;
        }
        __syncthreads();
    }
    // Publish per-query accumulators, then one inverse matvec per query.
    // Warp g owns query head g's accumulator (only that warp ran its rows).
    if (wave < rep) {
        s_acc[wave][d0 + 0] = oacc[wave][0];
        s_acc[wave][d0 + 1] = oacc[wave][1];
        s_acc[wave][d0 + 2] = oacc[wave][2];
        s_acc[wave][d0 + 3] = oacc[wave][3];
        if (lane == 0) {
            s_max[wave] = omax[wave];
            s_sum[wave] = osum[wave];
        }
    }
    __syncthreads();
    float* dst = part + (((static_cast<size_t>(visit) * n_chunks_max + chunk) * n_kv + kh) * rep + 0) * kPartialStride;
    for (int g = 0; g < rep; ++g) {
        float* pg = dst + g * kPartialStride;
        if (tid == 0) {
            pg[128] = s_max[g];
            pg[129] = s_sum[g];
        }
        if (s_sum[g] > 0.0f) {
            // mt row tid = output dim: contiguous 128 halves from the table.
            const half_t* mtrow = mt + static_cast<size_t>(tid) * n;
            float out = 0.0f;
            for (int c = 0; c < n; ++c) out += s_acc[g][c] * static_cast<float>(mtrow[c]);
            out += s_sum[g] * static_cast<float>(mu[tid]);
            pg[tid] = out;
        } else {
            pg[tid] = 0.0f;
        }
    }
#else
    (void)codes; (void)tables; (void)qt; (void)meta; (void)rel_bias; (void)max_rel; (void)cur_pos;
    (void)visit; (void)chunk; (void)n_chunks_max; (void)n_kv; (void)n_q_heads; (void)nrows;
    (void)resmap; (void)part;
#endif
}

// Precise pass: exact attention over the resident exact rows (slot order) and
// the exact tail [tail_start, cur_pos].  One partial per (visit, kv_head, query).
// Grid (n_kv), block 256 (8 waves).
__global__ void __launch_bounds__(256) k_kvq_precise(
    const float* __restrict__ Q,             // [n_q_heads][128]
    const float* __restrict__ rel_bias,      // [n_q_heads][max_rel] or null
    const float* __restrict__ sink_logit,    // [n_q_heads] or null
    int max_rel, int cur_pos, int tail_start, int visit, int n_kv, int n_q_heads, float qscale,
    const uint8_t* __restrict__ resident,    // [kv_head][kResidentSlots][272]
    const int32_t* __restrict__ resident_pos,
    const int32_t* __restrict__ page_table, int max_pages, int slot_id,
    const uint8_t* __restrict__ k_pool, const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales, const float* __restrict__ v_scales,
    float* __restrict__ part) {  // [visit][kv_head][G][130]
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kh = blockIdx.x;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    const int d0 = lane * 4;
    resident += (static_cast<size_t>(visit) * n_kv + kh) * kResidentSlots * kResidentRowBytes;
    resident_pos += (static_cast<size_t>(visit) * n_kv + kh) * kResidentSlots;
    float q0[4], q1[4], q2[4], q3[4];
    float mx[4], sm[4];
    float a0[4], a1[4], a2[4], a3[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int qh = kh * rep + (g < rep ? g : rep - 1);
        const float4 qv = *reinterpret_cast<const float4*>(Q + static_cast<size_t>(qh) * n + d0);
        q0[g] = qv.x * qscale;
        q1[g] = qv.y * qscale;
        q2[g] = qv.z * qscale;
        q3[g] = qv.w * qscale;
        const bool snk = (g < rep && wave == 0 && sink_logit);
        mx[g] = snk ? sink_logit[qh] : -1e30f;
        sm[g] = snk ? 1.0f : 0.0f;
        a0[g] = a1[g] = a2[g] = a3[g] = 0.0f;
    }
    const float* rb_row[4];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int qh = kh * rep + (g < rep ? g : rep - 1);
        rb_row[g] = (g < rep && rel_bias) ? rel_bias + static_cast<size_t>(qh) * max_rel : nullptr;
    }
    // ---- resident rows, slot order, wave-strided ----
    for (int slot = wave; slot < kResidentSlots; slot += 8) {
        const int row = resident_pos[slot];
        if (row < 0) continue;
        const uint8_t* krow = resident + static_cast<size_t>(slot) * kResidentRowBytes;
        const uint8_t* vrow = krow + n;
        const float ks = *reinterpret_cast<const float*>(krow + 2 * n);
        const float vs = *(reinterpret_cast<const float*>(krow + 2 * n) + 1);
        const int dist = cur_pos - row;
        float kv[4], vv[4];
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(krow + d0);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(vrow + d0);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = e4m3fn_to_f32(static_cast<uint8_t>((kw >> (8 * i)) & 0xFFu)) * ks;
            vv[i] = e4m3fn_to_f32(static_cast<uint8_t>((vw >> (8 * i)) & 0xFFu)) * vs;
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= rep) break;
            float sc = q0[g] * kv[0] + q1[g] * kv[1] + q2[g] * kv[2] + q3[g] * kv[3];
            sc = wave32_sum(sc);
            if (rb_row[g] && dist >= 0 && dist < max_rel) sc += rb_row[g][dist];
            const float nm = fmaxf(mx[g], sc);
            const float alpha = __expf(mx[g] - nm);
            const float beta = __expf(sc - nm);
            a0[g] = a0[g] * alpha + beta * vv[0];
            a1[g] = a1[g] * alpha + beta * vv[1];
            a2[g] = a2[g] * alpha + beta * vv[2];
            a3[g] = a3[g] * alpha + beta * vv[3];
            sm[g] = sm[g] * alpha + beta;
            mx[g] = nm;
        }
    }
    // ---- exact tail rows from the VRAM fp8 pool ----
    const int elems = n_kv * n;
    const int32_t* pt_row = page_table + slot_id * max_pages;
    for (int row = tail_start + wave; row <= cur_pos; row += 8) {
        if (row < 0) continue;
        const int phys = pt_row[row >> 6];
        const size_t tok_base = static_cast<size_t>(phys) * 64 + (row & 63);
        const size_t bas = tok_base * elems + kh * n + d0;
        const float ks = k_scales ? k_scales[tok_base] : 1.0f;
        const float vs = v_scales ? v_scales[tok_base] : 1.0f;
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(k_pool + bas);
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(v_pool + bas);
        float kv[4], vv[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kv[i] = e4m3fn_to_f32(static_cast<uint8_t>((kw >> (8 * i)) & 0xFFu)) * ks;
            vv[i] = e4m3fn_to_f32(static_cast<uint8_t>((vw >> (8 * i)) & 0xFFu)) * vs;
        }
        const int dist = cur_pos - row;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (g >= rep) break;
            float sc = q0[g] * kv[0] + q1[g] * kv[1] + q2[g] * kv[2] + q3[g] * kv[3];
            sc = wave32_sum(sc);
            if (rb_row[g] && dist >= 0 && dist < max_rel) sc += rb_row[g][dist];
            const float nm = fmaxf(mx[g], sc);
            const float alpha = __expf(mx[g] - nm);
            const float beta = __expf(sc - nm);
            a0[g] = a0[g] * alpha + beta * vv[0];
            a1[g] = a1[g] * alpha + beta * vv[1];
            a2[g] = a2[g] * alpha + beta * vv[2];
            a3[g] = a3[g] * alpha + beta * vv[3];
            sm[g] = sm[g] * alpha + beta;
            mx[g] = nm;
        }
    }
    // ---- merge the 8 waves in wave order (fixed) ----
    __shared__ float s_max[4][8], s_sum[4][8];
    __shared__ float4 s_o[4][8][32];
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g >= rep) break;
        if (lane == 0) {
            s_max[g][wave] = mx[g];
            s_sum[g][wave] = sm[g];
        }
        s_o[g][wave][lane] = make_float4(a0[g], a1[g], a2[g], a3[g]);
    }
    __syncthreads();
    if (wave == 0) {
        for (int g = 0; g < rep; ++g) {
            float gmax = -1e30f;
#pragma unroll
            for (int w = 0; w < 8; ++w) gmax = fmaxf(gmax, s_max[g][w]);
            float tot = 0.0f;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_sum[g][w] > 0.0f) {
                    const float wt = __expf(s_max[g][w] - gmax);
                    tot += wt * s_sum[g][w];
                    const float4 p = s_o[g][w][lane];
                    r0 = fmaf(wt, p.x, r0);
                    r1 = fmaf(wt, p.y, r1);
                    r2 = fmaf(wt, p.z, r2);
                    r3 = fmaf(wt, p.w, r3);
                }
            }
            float* pg = part + ((static_cast<size_t>(visit) * n_kv + kh) * rep + g) * kPartialStride;
            *reinterpret_cast<float4*>(pg + d0) = make_float4(r0, r1, r2, r3);
            if (lane == 0) {
                pg[128] = gmax;
                pg[129] = tot;
            }
        }
    }
}

// Fixed-order LSE merge: coarse chunks 0..n_chunks-1 (ascending), then the
// precise partial; applies sigmoid(gate_attn) and writes the visit's output.
// Grid (n_q_heads, 1), block 32.
__global__ void __launch_bounds__(32) k_kvq_merge(
    const float* __restrict__ part_coarse,   // [visit][n_chunks_max][n_kv][G][130]
    const float* __restrict__ part_precise,  // [visit][n_kv][G][130]
    const float* __restrict__ gate_attn,     // [n_q_heads][128] for this token, or null
    int visit, int n_chunks, int n_chunks_max, int n_kv, int n_q_heads,
    float* __restrict__ O_out) {
    const int qh = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int n = kHeadDim;
    const int rep = n_q_heads / n_kv;
    const int kh = qh / rep;
    const int g = qh - kh * rep;
    const int d0 = lane * 4;
    float gmax = -1e30f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* p = part_coarse + (((static_cast<size_t>(visit) * n_chunks_max + c) * n_kv + kh) * rep + g) * kPartialStride;
        gmax = fmaxf(gmax, p[128]);
    }
    const float* pp = part_precise + ((static_cast<size_t>(visit) * n_kv + kh) * rep + g) * kPartialStride;
    gmax = fmaxf(gmax, pp[128]);
    float tot = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (int c = 0; c < n_chunks; ++c) {
        const float* p = part_coarse + (((static_cast<size_t>(visit) * n_chunks_max + c) * n_kv + kh) * rep + g) * kPartialStride;
        const float ls = p[129];
        if (ls > 0.0f) {
            const float wt = __expf(p[128] - gmax);
            tot += wt * ls;
            const float4 v = *reinterpret_cast<const float4*>(p + d0);
            r0 = fmaf(wt, v.x, r0);
            r1 = fmaf(wt, v.y, r1);
            r2 = fmaf(wt, v.z, r2);
            r3 = fmaf(wt, v.w, r3);
        }
    }
    if (pp[129] > 0.0f) {
        const float wt = __expf(pp[128] - gmax);
        tot += wt * pp[129];
        const float4 v = *reinterpret_cast<const float4*>(pp + d0);
        r0 = fmaf(wt, v.x, r0);
        r1 = fmaf(wt, v.y, r1);
        r2 = fmaf(wt, v.z, r2);
        r3 = fmaf(wt, v.w, r3);
    }
    const float inv = 1.0f / fmaxf(tot, 1e-30f);
    r0 *= inv;
    r1 *= inv;
    r2 *= inv;
    r3 *= inv;
    if (gate_attn != nullptr) {
        const float4 gv = *reinterpret_cast<const float4*>(gate_attn + static_cast<size_t>(qh) * n + d0);
        r0 *= 1.0f / (1.0f + __expf(-gv.x));
        r1 *= 1.0f / (1.0f + __expf(-gv.y));
        r2 *= 1.0f / (1.0f + __expf(-gv.z));
        r3 *= 1.0f / (1.0f + __expf(-gv.w));
    }
    *reinterpret_cast<float4*>(O_out + static_cast<size_t>(qh) * n + d0) = make_float4(r0, r1, r2, r3);
}

}  // namespace kvq2dev
}  // namespace strata::inkling2::hip
