// engine/src/ngram/cuda_ple_sm86.cu
// RTX 3060 (sm_86) 12 GB VRAM Resident / Tiered Qwen4 PLE Engine.
// Hardware invariants:
//   - Strictly uses cudaHostAlloc + cudaMemcpyAsync DMA (ZERO cudaHostRegisterMapped!)
//   - 0 B ptxas spills across all kernels, 0 B dynamic allocations during inference
//   - Streaming double-buffered upload with POSIX_FADV_DONTNEED (0 B OS page-cache bloat)
//   - Pre-captured CUDA Graphs for decode windows T=1..6 (16..96 rows)
//   - Exact bit-for-bit FP32 dequant parity with engine/include/strata/artifact/dequant.hpp
#include "strata/ngram/cuda_ple_sm86.h"
#include "strata/ngram/cuda_ple_compact.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr size_t   kMaxChunkRows  = 4096;  // 256 tokens * 16 heads (2.0 MiB FP32 staging per slot)
constexpr size_t   kUploadChunkB  = 32ull << 20; // 32 MiB streaming upload staging (x2 double-buffered)
constexpr int32_t  kGraphCounts[] = {16, 32, 48, 64, 80, 96}; // T=1..6 decode windows
constexpr int      kNumGraphs     = 6;

__constant__ int8_t kIq4NlDev[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static constexpr int8_t kIq4NlHost[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

inline void set_err(char* buf, size_t cap, const char* msg) noexcept {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg ? msg : "unknown error");
}

inline void set_cuda_err(char* buf, size_t cap, const char* ctx, cudaError_t ce) noexcept {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "cuda_ple_sm86: %s: %s (%d)", ctx, cudaGetErrorString(ce), static_cast<int>(ce));
}

inline uint32_t block_bytes_for_format(int32_t fmt) noexcept {
    switch (fmt) {
        case STRATA_PLE_CUDA_FMT_IQ4_NL: return 18u;
        case STRATA_PLE_CUDA_FMT_Q5_1:   return 24u;
        case STRATA_PLE_CUDA_FMT_Q8_0:   return 34u;
        case STRATA_PLE_CUDA_FMT_Q5_0:   return 22u;
        case STRATA_PLE_CUDA_FMT_Q4_0:   return 18u;
        default:                         return 0u;
    }
}

// ---- Host-side exact FP16 -> FP32 & dequant (used only for tiered host tail when vram_rows < total_rows) ----
inline float host_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline uint16_t host_u16(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t host_u32(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void host_dequant_row(int32_t fmt, const uint8_t* row, uint32_t head_dim, float* out) noexcept {
    const uint32_t n_blks = head_dim >> 5;
    switch (fmt) {
        case STRATA_PLE_CUDA_FMT_IQ4_NL:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 18u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint8_t* qs = bp + 2;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    o[j]      = d * static_cast<float>(kIq4NlHost[qs[j] & 0x0Fu]);
                    o[j + 16] = d * static_cast<float>(kIq4NlHost[qs[j] >> 4]);
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q5_1:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 24u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const float m = host_fp16_to_fp32(host_u16(bp + 2));
                const uint32_t h = host_u32(bp + 4);
                const uint8_t* qs = bp + 8;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16)) & 1u) << 4);
                    o[j]      = static_cast<float>(x0) * d + m;
                    o[j + 16] = static_cast<float>(x1) * d + m;
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q8_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 34u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                float* o = out + b * 32u;
                for (int j = 0; j < 32; ++j) o[j] = static_cast<float>(qs[j]) * d;
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q5_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 22u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint32_t h = host_u32(bp + 2);
                const uint8_t* qs = bp + 6;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    const int x0 = static_cast<int>(qs[j] & 0x0Fu) | static_cast<int>(((h >> j) & 1u) << 4);
                    const int x1 = static_cast<int>(qs[j] >> 4)    | static_cast<int>(((h >> (j + 16)) & 1u) << 4);
                    o[j]      = static_cast<float>(x0 - 16) * d;
                    o[j + 16] = static_cast<float>(x1 - 16) * d;
                }
            }
            break;
        case STRATA_PLE_CUDA_FMT_Q4_0:
            for (uint32_t b = 0; b < n_blks; ++b) {
                const uint8_t* bp = row + b * 18u;
                const float d = host_fp16_to_fp32(host_u16(bp));
                const uint8_t* qs = bp + 2;
                float* o = out + b * 32u;
                for (int j = 0; j < 16; ++j) {
                    o[j]      = static_cast<float>(static_cast<int>(qs[j] & 0x0Fu) - 8) * d;
                    o[j + 16] = static_cast<float>(static_cast<int>(qs[j] >> 4) - 8) * d;
                }
            }
            break;
        default:
            std::memset(out, 0, static_cast<size_t>(head_dim) * sizeof(float));
            break;
    }
}

// ---- Device helpers (0 B spill, 1 warp = 32 output floats = 1 quant block) ----
__device__ __forceinline__ uint16_t dev_load_u16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t dev_load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

template <int32_t FMT>
__global__ void __launch_bounds__(160, 4)
ple_gather_dequant_f32_kernel(
    const uint8_t* __restrict__ d_table,
    const uint32_t* __restrict__ d_row_ids,
    float* __restrict__ d_out,
    uint64_t vram_rows,
    uint32_t head_dim,
    uint32_t row_bytes) {
    const uint32_t req_idx = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (tid >= head_dim) return;

    const uint32_t r = d_row_ids[req_idx];
    float* dst = d_out + static_cast<size_t>(req_idx) * head_dim;
    if (static_cast<uint64_t>(r) >= vram_rows) {
        dst[tid] = 0.0f;
        return;
    }

    const uint32_t blk  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint8_t* row  = d_table + static_cast<uint64_t>(r) * row_bytes;
    float val = 0.0f;

    if constexpr (FMT == STRATA_PLE_CUDA_FMT_IQ4_NL) {
        const uint8_t* bp = row + blk * 18u;
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp)));
        const uint8_t qb = bp[2u + (lane & 15u)];
        const uint32_t code = (lane < 16u) ? (qb & 0x0Fu) : (qb >> 4);
        val = __fmul_rn(d, static_cast<float>(kIq4NlDev[code]));
    } else if constexpr (FMT == STRATA_PLE_CUDA_FMT_Q5_1) {
        const uint8_t* bp = row + blk * 24u;
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp)));
        const float m = __half2float(__ushort_as_half(dev_load_u16(bp + 2u)));
        const uint32_t h = dev_load_u32(bp + 4u);
        const uint8_t qb = bp[8u + (lane & 15u)];
        const uint32_t q4 = (lane < 16u) ? (qb & 0x0Fu) : (qb >> 4);
        const uint32_t q5 = q4 | (((h >> lane) & 1u) << 4);
        val = __fadd_rn(__fmul_rn(static_cast<float>(q5), d), m);
    } else if constexpr (FMT == STRATA_PLE_CUDA_FMT_Q8_0) {
        const uint8_t* bp = row + blk * 34u;
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp)));
        const int8_t q = static_cast<int8_t>(bp[2u + lane]);
        val = __fmul_rn(static_cast<float>(q), d);
    } else if constexpr (FMT == STRATA_PLE_CUDA_FMT_Q5_0) {
        const uint8_t* bp = row + blk * 22u;
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp)));
        const uint32_t h = dev_load_u32(bp + 2u);
        const uint8_t qb = bp[6u + (lane & 15u)];
        const uint32_t q4 = (lane < 16u) ? (qb & 0x0Fu) : (qb >> 4);
        const int q5 = static_cast<int>(q4 | (((h >> lane) & 1u) << 4)) - 16;
        val = __fmul_rn(static_cast<float>(q5), d);
    } else if constexpr (FMT == STRATA_PLE_CUDA_FMT_Q4_0) {
        const uint8_t* bp = row + blk * 18u;
        const float d = __half2float(__ushort_as_half(dev_load_u16(bp)));
        const uint8_t qb = bp[2u + (lane & 15u)];
        const int q4 = static_cast<int>((lane < 16u) ? (qb & 0x0Fu) : (qb >> 4)) - 8;
        val = __fmul_rn(static_cast<float>(q4), d);
    }
    dst[tid] = val;
}

__global__ void __launch_bounds__(192, 4)
ple_gather_raw_kernel(
    const uint8_t* __restrict__ d_table,
    const uint32_t* __restrict__ d_row_ids,
    uint8_t* __restrict__ d_out,
    uint64_t vram_rows,
    uint32_t row_bytes,
    int32_t format) {
    const uint32_t req_idx = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    if (tid >= row_bytes) return;

    const uint32_t r = d_row_ids[req_idx];
    uint8_t* dst = d_out + static_cast<size_t>(req_idx) * row_bytes;
    if (static_cast<uint64_t>(r) >= vram_rows) {
        if (format == STRATA_PLE_CUDA_FMT_IQ4_NL) {
            const uint32_t off_in_blk = tid % 18u;
            dst[tid] = (off_in_blk < 2u) ? 0x00u : 0x88u;
        } else {
            dst[tid] = 0x00u;
        }
        return;
    }
    dst[tid] = d_table[static_cast<uint64_t>(r) * row_bytes + tid];
}

void launch_dequant_f32(int32_t fmt, uint32_t count, uint32_t head_dim, uint32_t row_bytes,
                        const uint8_t* d_table, const uint32_t* d_ids, float* d_out,
                        uint64_t vram_rows, cudaStream_t stream) {
    switch (fmt) {
        case STRATA_PLE_CUDA_FMT_IQ4_NL:
            ple_gather_dequant_f32_kernel<STRATA_PLE_CUDA_FMT_IQ4_NL><<<count, head_dim, 0, stream>>>(
                d_table, d_ids, d_out, vram_rows, head_dim, row_bytes);
            break;
        case STRATA_PLE_CUDA_FMT_Q5_1:
            ple_gather_dequant_f32_kernel<STRATA_PLE_CUDA_FMT_Q5_1><<<count, head_dim, 0, stream>>>(
                d_table, d_ids, d_out, vram_rows, head_dim, row_bytes);
            break;
        case STRATA_PLE_CUDA_FMT_Q8_0:
            ple_gather_dequant_f32_kernel<STRATA_PLE_CUDA_FMT_Q8_0><<<count, head_dim, 0, stream>>>(
                d_table, d_ids, d_out, vram_rows, head_dim, row_bytes);
            break;
        case STRATA_PLE_CUDA_FMT_Q5_0:
            ple_gather_dequant_f32_kernel<STRATA_PLE_CUDA_FMT_Q5_0><<<count, head_dim, 0, stream>>>(
                d_table, d_ids, d_out, vram_rows, head_dim, row_bytes);
            break;
        case STRATA_PLE_CUDA_FMT_Q4_0:
            ple_gather_dequant_f32_kernel<STRATA_PLE_CUDA_FMT_Q4_0><<<count, head_dim, 0, stream>>>(
                d_table, d_ids, d_out, vram_rows, head_dim, row_bytes);
            break;
        default:
            break;
    }
}

struct CudaPleEngine {
    int32_t  device_index{0};
    int32_t  format{0};
    uint32_t head_dim{128};
    uint32_t row_bytes{72};
    uint64_t total_rows{0};
    uint64_t vram_rows{0};
    uint64_t host_rows{0};
    uint64_t vram_bytes{0};
    uint64_t host_bytes{0};
    double   upload_ms{0.0};
    double   gather_ms{0.0};
    uint64_t gather_calls{0};
    uint64_t gather_rows{0};
    char     device_name[128]{};

    uint8_t* d_table{nullptr};
    uint8_t* host_tail{nullptr}; // mmap anonymous (MADV_HUGEPAGE), 0 when 100% VRAM
    bool compact_resident_rows{false};
    bool dedup_rows{false};
    bool host_tail_locked{false};
    uint32_t compact_positions[2][kMaxChunkRows]{};
    std::unique_ptr<strata::ngram::CudaPleUniquePlan<kMaxChunkRows>[]> unique_plan;

    // Double-buffered streams and staging (strictly cudaHostAlloc, ZERO cudaHostRegisterMapped!)
    cudaStream_t streams[2]{nullptr, nullptr};
    uint32_t*    d_ids[2]{nullptr, nullptr};
    float*       d_out_f32[2]{nullptr, nullptr};
    uint8_t*     d_out_raw[2]{nullptr, nullptr};
    uint32_t*    h_ids[2]{nullptr, nullptr};
    float*       h_out_f32[2]{nullptr, nullptr};
    uint8_t*     h_out_raw[2]{nullptr, nullptr};

    // Pre-captured CUDA Graphs on slot 0 for decode windows T=1..6 (16..96 rows)
    cudaGraphExec_t f32_graphs[kNumGraphs]{};
    cudaGraphExec_t raw_graphs[kNumGraphs]{};

    std::mutex mu;

    void destroy() noexcept {
        (void)cudaSetDevice(device_index);
        for (int i = 0; i < kNumGraphs; ++i) {
            if (f32_graphs[i]) { (void)cudaGraphExecDestroy(f32_graphs[i]); f32_graphs[i] = nullptr; }
            if (raw_graphs[i]) { (void)cudaGraphExecDestroy(raw_graphs[i]); raw_graphs[i] = nullptr; }
        }
        for (int s = 0; s < 2; ++s) {
            if (streams[s])   { (void)cudaStreamSynchronize(streams[s]); (void)cudaStreamDestroy(streams[s]); streams[s] = nullptr; }
            if (d_ids[s])     { (void)cudaFree(d_ids[s]); d_ids[s] = nullptr; }
            if (d_out_f32[s]) { (void)cudaFree(d_out_f32[s]); d_out_f32[s] = nullptr; }
            if (d_out_raw[s]) { (void)cudaFree(d_out_raw[s]); d_out_raw[s] = nullptr; }
            if (h_ids[s])     { (void)cudaFreeHost(h_ids[s]); h_ids[s] = nullptr; }
            if (h_out_f32[s]) { (void)cudaFreeHost(h_out_f32[s]); h_out_f32[s] = nullptr; }
            if (h_out_raw[s]) { (void)cudaFreeHost(h_out_raw[s]); h_out_raw[s] = nullptr; }
        }
        if (d_table) { (void)cudaFree(d_table); d_table = nullptr; }
        if (host_tail && host_bytes > 0) {
            (void)munmap(host_tail, host_bytes);
            host_tail = nullptr;
        }
        host_bytes = 0;
        vram_bytes = 0;
    }

    ~CudaPleEngine() { destroy(); }
};

bool pread_exact(int fd, uint8_t* dst, size_t bytes, uint64_t off, char* err_buf, size_t err_cap) {
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, dst + done, bytes - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            std::snprintf(err_buf, err_cap, "cuda_ple_sm86: pread failed at off=%llu: %s",
                          static_cast<unsigned long long>(off + done), std::strerror(errno));
            return false;
        }
        if (n == 0) {
            std::snprintf(err_buf, err_cap, "cuda_ple_sm86: unexpected EOF at off=%llu",
                          static_cast<unsigned long long>(off + done));
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

int graph_index_for_count(size_t n) noexcept {
    for (int i = 0; i < kNumGraphs; ++i) {
        if (n == static_cast<size_t>(kGraphCounts[i])) return i;
    }
    return -1;
}

// Reuse the same raw and FP32 kernels, compacting request IDs only.
struct CompactPending {
    uint8_t* out=nullptr;
    size_t count=0, selected=0;
};

template<bool Raw>
cudaError_t enqueue_compact_chunk(CudaPleEngine& eng, const uint32_t* ids,
                                size_t count, void* output, int slot, CompactPending& pending) {
    const size_t row_size = Raw ? eng.row_bytes : eng.head_dim*sizeof(float);
    auto* out = static_cast<uint8_t*>(output);
    auto* gpu_out = Raw ? eng.d_out_raw[slot] : reinterpret_cast<uint8_t*>(eng.d_out_f32[slot]);
    auto* host_out = Raw ? eng.h_out_raw[slot] : reinterpret_cast<uint8_t*>(eng.h_out_f32[slot]);
    const size_t selected = eng.dedup_rows
        ? eng.unique_plan[slot].build(ids,count,eng.vram_rows,eng.total_rows,
                                       eng.h_ids[slot],eng.compact_positions[slot])
        : strata::ngram::compact_cuda_ple_rows(ids,count,eng.vram_rows,
                                                eng.h_ids[slot],eng.compact_positions[slot]);
    cudaError_t ce = cudaSuccess;
    if (selected) {
        const int graph = graph_index_for_count(selected);
        const auto exec = slot == 0 && graph >= 0 ? (Raw ? eng.raw_graphs[graph] : eng.f32_graphs[graph]) : nullptr;
        if (exec) ce = cudaGraphLaunch(exec, eng.streams[slot]);
        else {
            ce = cudaMemcpyAsync(eng.d_ids[slot], eng.h_ids[slot], selected*sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, eng.streams[slot]);
            if (ce == cudaSuccess) {
                if constexpr (Raw) {
                    ple_gather_raw_kernel<<<static_cast<uint32_t>(selected), eng.row_bytes, 0, eng.streams[slot]>>>(
                        eng.d_table, eng.d_ids[slot], eng.d_out_raw[slot], eng.vram_rows, eng.row_bytes, eng.format);
                } else {
                    launch_dequant_f32(eng.format, static_cast<uint32_t>(selected), eng.head_dim,
                        eng.row_bytes, eng.d_table, eng.d_ids[slot], eng.d_out_f32[slot], eng.vram_rows, eng.streams[slot]);
                }
                ce = cudaGetLastError();
                if (ce == cudaSuccess)
                    ce = cudaMemcpyAsync(host_out, gpu_out, selected*row_size,
                                         cudaMemcpyDeviceToHost, eng.streams[slot]);
            }
        }
        if (ce != cudaSuccess) {
            (void)cudaStreamSynchronize(eng.streams[slot]);
            return ce;
        }
    }
    for (size_t i=0; i<count; ++i) {
        if (eng.dedup_rows && !eng.unique_plan[slot].is_first(i)) continue;
        const uint64_t id = ids[i];
        if (id < eng.vram_rows) continue;
        auto* dst = out + i*row_size;
        if (id >= eng.total_rows) {
            if constexpr (Raw) strata::ngram::cuda_ple_zero_raw(dst, eng.row_bytes, eng.format);
            else std::memset(dst, 0, row_size);
        } else {
            const auto* row = eng.host_tail + (id-eng.vram_rows)*eng.row_bytes;
            if constexpr (Raw) std::memcpy(dst, row, row_size);
            else host_dequant_row(eng.format, row, eng.head_dim, reinterpret_cast<float*>(dst));
        }
    }
    pending={out,count,selected};
    return cudaSuccess;
}

template<bool Raw>
cudaError_t retire_compact_chunk(CudaPleEngine& eng, int slot, CompactPending& pending) {
    if (!pending.out) return cudaSuccess;
    const size_t row_size = Raw ? eng.row_bytes : eng.head_dim*sizeof(float);
    auto* out = pending.out;
    const auto* host_out = Raw ? eng.h_out_raw[slot] : reinterpret_cast<uint8_t*>(eng.h_out_f32[slot]);
    if (pending.selected) {
        const auto ce = cudaStreamSynchronize(eng.streams[slot]);
        if (ce != cudaSuccess) return ce;
        strata::ngram::scatter_cuda_ple_runs(eng.compact_positions[slot],pending.selected,
            [&](size_t src,size_t dst,size_t len) {
                std::memcpy(out+dst*row_size,host_out+src*row_size,len*row_size);
            });
    }
    if (eng.dedup_rows)
        eng.unique_plan[slot].scatter_duplicates(pending.count,[&](size_t src,size_t dst,size_t len) {
            std::memcpy(out+dst*row_size,out+src*row_size,len*row_size);
        });
    pending={};
    return cudaSuccess;
}

template<bool Raw>
cudaError_t gather_compact_chunk(CudaPleEngine& eng, const uint32_t* ids,
                                size_t count, void* output) {
    CompactPending pending{};
    auto ce=enqueue_compact_chunk<Raw>(eng,ids,count,output,0,pending);
    return ce==cudaSuccess ? retire_compact_chunk<Raw>(eng,0,pending) : ce;
}

template<bool Raw>
cudaError_t gather_dedup_requests(CudaPleEngine& eng,const uint32_t* ids,size_t count,void* output) {
    const size_t row_size=Raw?eng.row_bytes:eng.head_dim*sizeof(float);
    auto* out=static_cast<uint8_t*>(output);
    CompactPending pending[2]{};
    int slot=0;
    auto drain_error=[&](cudaError_t ce) {
        // Other slot may still own pending pinned/device buffers.
        (void)cudaStreamSynchronize(eng.streams[0]);
        (void)cudaStreamSynchronize(eng.streams[1]);
        return ce;
    };
    for (size_t off=0;off<count;) {
        auto ce=retire_compact_chunk<Raw>(eng,slot,pending[slot]);
        if (ce!=cudaSuccess) return drain_error(ce);
        const size_t n=std::min(kMaxChunkRows,count-off);
        ce=enqueue_compact_chunk<Raw>(eng,ids+off,n,out+off*row_size,slot,pending[slot]);
        if (ce!=cudaSuccess) return drain_error(ce);
        off+=n; slot^=1;
    }
    for(int i=0;i<2;++i) {
        const auto ce=retire_compact_chunk<Raw>(eng,i,pending[i]);
        if (ce!=cudaSuccess) return drain_error(ce);
    }
    return cudaSuccess;
}

} // namespace

extern "C" {

void* strata_ple_cuda_open(
    int32_t device_index,
    const char* file_path,
    uint64_t table_offset,
    uint64_t n_rows,
    uint32_t head_dim,
    uint32_t row_bytes,
    int32_t format,
    uint64_t reserve_vram_bytes,
    char* err_buf,
    size_t err_cap) {
    if (!file_path || !file_path[0] || n_rows == 0 || (head_dim != 128u && head_dim != 160u)) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: invalid geometry (head_dim must be 128 or 160)");
        return nullptr;
    }
    const uint32_t blk_b = block_bytes_for_format(format);
    if (blk_b == 0u || row_bytes != (head_dim >> 5) * blk_b) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: unsupported PLE format or row_bytes mismatch");
        return nullptr;
    }

    if (n_rows > uint64_t{UINT32_MAX} + 1 ||
        table_offset > uint64_t{INT64_MAX} ||
        n_rows > (uint64_t{INT64_MAX} - table_offset)/row_bytes ||
        reserve_vram_bytes > UINT64_MAX - (320ull << 20)) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: PLE size/reservation overflow");
        return nullptr;
    }
    const char* compact = std::getenv("STRATA_CUDA_SM86_PLE_COMPACT");
    const char* dedup = std::getenv("STRATA_CUDA_SM86_PLE_DEDUP");
    const char* strict = std::getenv("STRATA_STRICT_ZERO_SSD");
    const bool require_locked_host = strict && std::strcmp(strict, "1") == 0;
    int dev_count = 0;
    cudaError_t ce = cudaGetDeviceCount(&dev_count);
    if (ce != cudaSuccess || dev_count <= 0 || device_index < 0 || device_index >= dev_count) {
        set_cuda_err(err_buf, err_cap, "cudaGetDeviceCount", ce);
        return nullptr;
    }
    if ((ce = cudaSetDevice(device_index)) != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaSetDevice", ce);
        return nullptr;
    }

    cudaDeviceProp prop{};
    if ((ce = cudaGetDeviceProperties(&prop, device_index)) != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaGetDeviceProperties", ce);
        return nullptr;
    }
    if (prop.major != 8 || prop.minor != 6) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: PLE requires an sm_86 device");
        return nullptr;
    }
    size_t free_b = 0, total_b = 0;
    if ((ce = cudaMemGetInfo(&free_b, &total_b)) != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaMemGetInfo", ce);
        return nullptr;
    }

    const uint64_t total_table_bytes = n_rows * static_cast<uint64_t>(row_bytes);
    const uint64_t staging_overhead  = 64ull << 20; // streams + staging + graphs
    const uint64_t min_reserve       = reserve_vram_bytes + staging_overhead;
    if (free_b <= min_reserve + (256ull << 20)) {
        std::snprintf(err_buf, err_cap, "cuda_ple_sm86: insufficient free VRAM (%.1f MiB free, need > %.1f MiB reserve)",
                      static_cast<double>(free_b) / (1024.0 * 1024.0),
                      static_cast<double>(min_reserve) / (1024.0 * 1024.0));
        return nullptr;
    }

    const uint64_t usable_vram = static_cast<uint64_t>(free_b) - min_reserve;
    const uint64_t vram_rows   = (total_table_bytes <= usable_vram) ? n_rows : (usable_vram / row_bytes);
    const uint64_t host_rows   = n_rows - vram_rows;
    const uint64_t vram_bytes  = vram_rows * static_cast<uint64_t>(row_bytes);
    const uint64_t host_bytes  = host_rows * static_cast<uint64_t>(row_bytes);

    auto* eng = new (std::nothrow) CudaPleEngine();
    if (!eng) { set_err(err_buf, err_cap, "cuda_ple_sm86: OOM engine"); return nullptr; }
    eng->device_index = device_index;
    eng->compact_resident_rows = compact && std::strcmp(compact, "1") == 0;
    eng->dedup_rows = dedup && std::strcmp(dedup, "1") == 0;
    if (eng->dedup_rows) {
        eng->unique_plan.reset(new (std::nothrow) strata::ngram::CudaPleUniquePlan<kMaxChunkRows>[2]);
        if (!eng->unique_plan) {
            set_err(err_buf, err_cap, "cuda_ple_sm86: OOM dedup workspace");
            delete eng;
            return nullptr;
        }
    }
    eng->format       = format;
    eng->head_dim     = head_dim;
    eng->row_bytes    = row_bytes;
    eng->total_rows   = n_rows;
    eng->vram_rows    = vram_rows;
    eng->host_rows    = host_rows;
    eng->vram_bytes   = vram_bytes;
    eng->host_bytes   = host_bytes;
    std::snprintf(eng->device_name, sizeof(eng->device_name), "%.110s (sm_%d%d)", prop.name, prop.major, prop.minor);

    // 1. Allocate VRAM table + double-buffered streams & pinned staging
    if ((ce = cudaMalloc(&eng->d_table, vram_bytes)) != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "cudaMalloc(d_table)", ce);
        delete eng;
        return nullptr;
    }
    for (int s = 0; s < 2; ++s) {
        if ((ce = cudaStreamCreateWithFlags(&eng->streams[s], cudaStreamNonBlocking)) != cudaSuccess ||
            (ce = cudaMalloc(&eng->d_ids[s], kMaxChunkRows * sizeof(uint32_t))) != cudaSuccess ||
            (ce = cudaMalloc(&eng->d_out_f32[s], kMaxChunkRows * head_dim * sizeof(float))) != cudaSuccess ||
            (ce = cudaMalloc(&eng->d_out_raw[s], kMaxChunkRows * row_bytes)) != cudaSuccess ||
            (ce = cudaHostAlloc(&eng->h_ids[s], kMaxChunkRows * sizeof(uint32_t), cudaHostAllocDefault)) != cudaSuccess ||
            (ce = cudaHostAlloc(&eng->h_out_f32[s], kMaxChunkRows * head_dim * sizeof(float), cudaHostAllocDefault)) != cudaSuccess ||
            (ce = cudaHostAlloc(&eng->h_out_raw[s], kMaxChunkRows * row_bytes, cudaHostAllocDefault)) != cudaSuccess) {
            set_cuda_err(err_buf, err_cap, "staging alloc", ce);
            delete eng;
            return nullptr;
        }
    }

    // 2. Stream file directly into RTX 3060 VRAM using double-buffered 32 MiB pinned staging + DONTNEED
    const int fd = ::open(file_path, O_RDONLY);
    if (fd < 0) {
        std::snprintf(err_buf, err_cap, "cuda_ple_sm86: open(%s): %s", file_path, std::strerror(errno));
        delete eng;
        return nullptr;
    }
    (void)posix_fadvise(fd, static_cast<off_t>(table_offset), static_cast<off_t>(total_table_bytes), POSIX_FADV_SEQUENTIAL);

    uint8_t* up_buf[2] = {nullptr, nullptr};
    cudaEvent_t up_ev[2] = {nullptr, nullptr};
    for (int b = 0; b < 2; ++b) {
        if ((ce = cudaHostAlloc(&up_buf[b], kUploadChunkB, cudaHostAllocDefault)) != cudaSuccess ||
            (ce = cudaEventCreateWithFlags(&up_ev[b], cudaEventDisableTiming)) != cudaSuccess) {
            set_cuda_err(err_buf, err_cap, "upload staging alloc", ce);
            for (int j = 0; j <= b; ++j) {
                if (up_ev[j]) (void)cudaEventDestroy(up_ev[j]);
                if (up_buf[j]) (void)cudaFreeHost(up_buf[j]);
            }
            ::close(fd);
            delete eng;
            return nullptr;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    bool ok = true;
    int slot = 0;
    bool slot_busy[2] = {false, false};
    for (uint64_t off = 0; off < vram_bytes; ) {
        const size_t cnt = static_cast<size_t>(std::min<uint64_t>(kUploadChunkB, vram_bytes - off));
        if (slot_busy[slot]) {
            if ((ce = cudaEventSynchronize(up_ev[slot])) != cudaSuccess) {
                set_cuda_err(err_buf, err_cap, "upload sync", ce);
                ok = false;
                break;
            }
            slot_busy[slot] = false;
        }
        if (!pread_exact(fd, up_buf[slot], cnt, table_offset + off, err_buf, err_cap)) {
            ok = false;
            break;
        }
        // Evict just-read pages from Linux OS page cache so 0 GiB host RAM stays polluted!
        (void)posix_fadvise(fd, static_cast<off_t>(table_offset + off), static_cast<off_t>(cnt), POSIX_FADV_DONTNEED);
        if ((ce = cudaMemcpyAsync(eng->d_table + off, up_buf[slot], cnt, cudaMemcpyHostToDevice, eng->streams[0])) != cudaSuccess ||
            (ce = cudaEventRecord(up_ev[slot], eng->streams[0])) != cudaSuccess) {
            set_cuda_err(err_buf, err_cap, "upload H2D", ce);
            ok = false;
            break;
        }
        slot_busy[slot] = true;
        slot ^= 1;
        off += cnt;
    }
    if (ok && (ce = cudaStreamSynchronize(eng->streams[0])) != cudaSuccess) {
        set_cuda_err(err_buf, err_cap, "upload final sync", ce);
        ok = false;
    }
    for (int b = 0; b < 2; ++b) {
        (void)cudaEventDestroy(up_ev[b]);
        (void)cudaFreeHost(up_buf[b]);
    }

    // 3. Optional tiered host-RAM tail for >12 GiB tables (Q5_1 / Q8_0): 0 B SSD after open!
    if (ok && host_bytes > 0) {
        void* p = ::mmap(nullptr, host_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) {
            std::snprintf(err_buf, err_cap, "cuda_ple_sm86: mmap host_tail (%.1f MiB) failed: %s",
                          static_cast<double>(host_bytes) / (1024.0 * 1024.0), std::strerror(errno));
            ok = false;
        } else {
            (void)::madvise(p, host_bytes, MADV_HUGEPAGE);
            eng->host_tail = static_cast<uint8_t*>(p);
            if (require_locked_host && ::mlock(p, host_bytes) != 0) {
                std::snprintf(err_buf, err_cap, "cuda_ple_sm86: strict host tail lock failed: %s", std::strerror(errno));
                ok = false;
            }
            if (require_locked_host && ok) eng->host_tail_locked = true;
            for (uint64_t off = 0; ok && off < host_bytes; ) {
                const size_t cnt = static_cast<size_t>(std::min<uint64_t>(kUploadChunkB, host_bytes - off));
                if (!pread_exact(fd, eng->host_tail + off, cnt, table_offset + vram_bytes + off, err_buf, err_cap)) {
                    ok = false;
                    break;
                }
                (void)posix_fadvise(fd, static_cast<off_t>(table_offset + vram_bytes + off), static_cast<off_t>(cnt), POSIX_FADV_DONTNEED);
                off += cnt;
            }
        }
    }
    ::close(fd);
    const auto t1 = std::chrono::steady_clock::now();
    eng->upload_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (!ok) {
        delete eng;
        return nullptr;
    }

    // 4. Pre-capture CUDA Graphs for decode windows T=1..6 (16..96 rows) -> 1 driver call!
    auto capture_f32 = [&](int idx) -> bool {
        const uint32_t cnt = static_cast<uint32_t>(kGraphCounts[idx]);
        cudaGraph_t g{nullptr};
        if (cudaStreamBeginCapture(eng->streams[0], cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
        (void)cudaMemcpyAsync(eng->d_ids[0], eng->h_ids[0], cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->streams[0]);
        launch_dequant_f32(eng->format, cnt, eng->head_dim, eng->row_bytes,
                           eng->d_table, eng->d_ids[0], eng->d_out_f32[0], eng->vram_rows, eng->streams[0]);
        (void)cudaMemcpyAsync(eng->h_out_f32[0], eng->d_out_f32[0],
                              static_cast<size_t>(cnt) * eng->head_dim * sizeof(float),
                              cudaMemcpyDeviceToHost, eng->streams[0]);
        if (cudaStreamEndCapture(eng->streams[0], &g) != cudaSuccess || !g) return false;
        const cudaError_t ie = cudaGraphInstantiate(&eng->f32_graphs[idx], g, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(g);
        return ie == cudaSuccess;
    };
    auto capture_raw = [&](int idx) -> bool {
        const uint32_t cnt = static_cast<uint32_t>(kGraphCounts[idx]);
        cudaGraph_t g{nullptr};
        if (cudaStreamBeginCapture(eng->streams[0], cudaStreamCaptureModeThreadLocal) != cudaSuccess) return false;
        (void)cudaMemcpyAsync(eng->d_ids[0], eng->h_ids[0], cnt * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->streams[0]);
        ple_gather_raw_kernel<<<cnt, eng->row_bytes, 0, eng->streams[0]>>>(
            eng->d_table, eng->d_ids[0], eng->d_out_raw[0], eng->vram_rows, eng->row_bytes, eng->format);
        (void)cudaMemcpyAsync(eng->h_out_raw[0], eng->d_out_raw[0],
                              static_cast<size_t>(cnt) * eng->row_bytes,
                              cudaMemcpyDeviceToHost, eng->streams[0]);
        if (cudaStreamEndCapture(eng->streams[0], &g) != cudaSuccess || !g) return false;
        const cudaError_t ie = cudaGraphInstantiate(&eng->raw_graphs[idx], g, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(g);
        return ie == cudaSuccess;
    };
    for (int i = 0; i < kNumGraphs; ++i) {
        (void)capture_f32(i);
        (void)capture_raw(i);
    }

    return static_cast<void*>(eng);
}

int strata_ple_cuda_gather_f32(
    void* handle,
    const uint32_t* row_ids,
    size_t n_rows_req,
    float* out_f32,
    char* err_buf,
    size_t err_cap) {
    if (n_rows_req == 0) return 1;
    if (!handle || !row_ids || !out_f32) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: null arg to gather_f32");
        return 0;
    }
    auto* eng = static_cast<CudaPleEngine*>(handle);
    if (n_rows_req > SIZE_MAX / (eng->head_dim*sizeof(float))) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: gather size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(eng->mu);

    const auto t0 = std::chrono::steady_clock::now();
    cudaError_t ce = cudaSetDevice(eng->device_index);
    if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaSetDevice", ce); return 0; }

    const uint32_t dim = eng->head_dim;
    const bool fully_vram = (eng->host_rows == 0);

    // Fast path: single chunk (covers all decode/verify windows and <= 256-token prefills)
    if (eng->dedup_rows) {
        ce = gather_dedup_requests<false>(*eng,row_ids,n_rows_req,out_f32);
        if (ce!=cudaSuccess) { set_cuda_err(err_buf,err_cap,"dedup gather_f32",ce); return 0; }
    } else if (n_rows_req <= kMaxChunkRows && eng->compact_resident_rows && !fully_vram) {
        ce = gather_compact_chunk<false>(*eng, row_ids, n_rows_req, out_f32);
        if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "compact gather_f32", ce); return 0; }
    } else if (n_rows_req <= kMaxChunkRows) {
        const int gidx = graph_index_for_count(n_rows_req);
        std::memcpy(eng->h_ids[0], row_ids, n_rows_req * sizeof(uint32_t));
        if (gidx >= 0 && eng->f32_graphs[gidx]) {
            ce = cudaGraphLaunch(eng->f32_graphs[gidx], eng->streams[0]);
        } else {
            ce = cudaMemcpyAsync(eng->d_ids[0], eng->h_ids[0], n_rows_req * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, eng->streams[0]);
            if (ce == cudaSuccess) {
                launch_dequant_f32(eng->format, static_cast<uint32_t>(n_rows_req), dim, eng->row_bytes,
                                   eng->d_table, eng->d_ids[0], eng->d_out_f32[0], eng->vram_rows, eng->streams[0]);
                ce = cudaMemcpyAsync(eng->h_out_f32[0], eng->d_out_f32[0],
                                     n_rows_req * dim * sizeof(float), cudaMemcpyDeviceToHost, eng->streams[0]);
            }
        }
        // Overlap host-tail dequantization with RTX 3060 GPU gather + DMA when tiered!
        if (!fully_vram && ce == cudaSuccess) {
            for (size_t i = 0; i < n_rows_req; ++i) {
                const uint64_t r = row_ids[i];
                if (r >= eng->vram_rows && r < eng->total_rows) {
                    host_dequant_row(eng->format, eng->host_tail + (r - eng->vram_rows) * eng->row_bytes,
                                     dim, out_f32 + i * dim);
                }
            }
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(eng->streams[0]);
        if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "gather_f32", ce); return 0; }

        if (fully_vram) {
            std::memcpy(out_f32, eng->h_out_f32[0], n_rows_req * dim * sizeof(float));
        } else {
            for (size_t i = 0; i < n_rows_req; ++i) {
                const uint64_t r = row_ids[i];
                if (r < eng->vram_rows || r >= eng->total_rows) {
                    std::memcpy(out_f32 + i * dim, eng->h_out_f32[0] + i * dim, dim * sizeof(float));
                }
            }
        }
    } else {
        // Double-buffered pipelined chunk loop for large prefill batches (4K..16K tokens!)
        struct Pending { size_t off; size_t cnt; bool active; };
        Pending pend[2] = {{0, 0, false}, {0, 0, false}};
        int cur = 0;
        for (size_t off = 0; off < n_rows_req; off += kMaxChunkRows) {
            const size_t cnt = std::min(kMaxChunkRows, n_rows_req - off);
            if (pend[cur].active) {
                if ((ce = cudaStreamSynchronize(eng->streams[cur])) != cudaSuccess) {
                    set_cuda_err(err_buf, err_cap, "gather_f32 chunk sync", ce);
                    return 0;
                }
                const size_t poff = pend[cur].off;
                const size_t pcnt = pend[cur].cnt;
                if (fully_vram) {
                    std::memcpy(out_f32 + poff * dim, eng->h_out_f32[cur], pcnt * dim * sizeof(float));
                } else {
                    for (size_t i = 0; i < pcnt; ++i) {
                        const uint64_t r = row_ids[poff + i];
                        if (r < eng->vram_rows || r >= eng->total_rows) {
                            std::memcpy(out_f32 + (poff + i) * dim, eng->h_out_f32[cur] + i * dim, dim * sizeof(float));
                        }
                    }
                }
                pend[cur].active = false;
            }
            std::memcpy(eng->h_ids[cur], row_ids + off, cnt * sizeof(uint32_t));
            if ((ce = cudaMemcpyAsync(eng->d_ids[cur], eng->h_ids[cur], cnt * sizeof(uint32_t),
                                      cudaMemcpyHostToDevice, eng->streams[cur])) != cudaSuccess) {
                set_cuda_err(err_buf, err_cap, "gather_f32 chunk H2D", ce);
                return 0;
            }
            launch_dequant_f32(eng->format, static_cast<uint32_t>(cnt), dim, eng->row_bytes,
                               eng->d_table, eng->d_ids[cur], eng->d_out_f32[cur], eng->vram_rows, eng->streams[cur]);
            if ((ce = cudaMemcpyAsync(eng->h_out_f32[cur], eng->d_out_f32[cur],
                                      cnt * dim * sizeof(float), cudaMemcpyDeviceToHost, eng->streams[cur])) != cudaSuccess) {
                set_cuda_err(err_buf, err_cap, "gather_f32 chunk D2H", ce);
                return 0;
            }
            pend[cur] = {off, cnt, true};
            if (!fully_vram) {
                for (size_t i = 0; i < cnt; ++i) {
                    const uint64_t r = row_ids[off + i];
                    if (r >= eng->vram_rows && r < eng->total_rows) {
                        host_dequant_row(eng->format, eng->host_tail + (r - eng->vram_rows) * eng->row_bytes,
                                         dim, out_f32 + (off + i) * dim);
                    }
                }
            }
            cur ^= 1;
        }
        for (int s = 0; s < 2; ++s) {
            const int idx = (cur + s) & 1;
            if (!pend[idx].active) continue;
            if ((ce = cudaStreamSynchronize(eng->streams[idx])) != cudaSuccess) {
                set_cuda_err(err_buf, err_cap, "gather_f32 tail sync", ce);
                return 0;
            }
            const size_t poff = pend[idx].off;
            const size_t pcnt = pend[idx].cnt;
            if (fully_vram) {
                std::memcpy(out_f32 + poff * dim, eng->h_out_f32[idx], pcnt * dim * sizeof(float));
            } else {
                for (size_t i = 0; i < pcnt; ++i) {
                    const uint64_t r = row_ids[poff + i];
                    if (r < eng->vram_rows || r >= eng->total_rows) {
                        std::memcpy(out_f32 + (poff + i) * dim, eng->h_out_f32[idx] + i * dim, dim * sizeof(float));
                    }
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    eng->gather_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    eng->gather_calls += 1;
    eng->gather_rows  += n_rows_req;
    return 1;
}

int strata_ple_cuda_gather_raw(
    void* handle,
    const uint32_t* row_ids,
    size_t n_rows_req,
    uint8_t* out_raw,
    char* err_buf,
    size_t err_cap) {
    if (n_rows_req == 0) return 1;
    if (!handle || !row_ids || !out_raw) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: null arg to gather_raw");
        return 0;
    }
    auto* eng = static_cast<CudaPleEngine*>(handle);
    if (n_rows_req > SIZE_MAX / (eng->row_bytes)) {
        set_err(err_buf, err_cap, "cuda_ple_sm86: gather size overflow");
        return 0;
    }
    std::lock_guard<std::mutex> lk(eng->mu);

    const auto t0 = std::chrono::steady_clock::now();
    cudaError_t ce = cudaSetDevice(eng->device_index);
    if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "cudaSetDevice", ce); return 0; }

    const uint32_t rb = eng->row_bytes;
    const bool fully_vram = (eng->host_rows == 0);

    if (eng->dedup_rows) {
        ce=gather_dedup_requests<true>(*eng,row_ids,n_rows_req,out_raw);
        if (ce!=cudaSuccess) { set_cuda_err(err_buf,err_cap,"dedup gather_raw",ce); return 0; }
    } else
    for (size_t off = 0; off < n_rows_req; off += kMaxChunkRows) {
        const size_t cnt = std::min(kMaxChunkRows, n_rows_req - off);
        if (eng->compact_resident_rows && !fully_vram) {
            ce = gather_compact_chunk<true>(*eng, row_ids+off, cnt, out_raw+off*rb);
            if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "compact gather_raw", ce); return 0; }
            continue;
        }
        const int gidx = (off == 0 && cnt == n_rows_req) ? graph_index_for_count(cnt) : -1;
        std::memcpy(eng->h_ids[0], row_ids + off, cnt * sizeof(uint32_t));
        if (gidx >= 0 && eng->raw_graphs[gidx]) {
            ce = cudaGraphLaunch(eng->raw_graphs[gidx], eng->streams[0]);
        } else {
            ce = cudaMemcpyAsync(eng->d_ids[0], eng->h_ids[0], cnt * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice, eng->streams[0]);
            if (ce == cudaSuccess) {
                ple_gather_raw_kernel<<<static_cast<uint32_t>(cnt), rb, 0, eng->streams[0]>>>(
                    eng->d_table, eng->d_ids[0], eng->d_out_raw[0], eng->vram_rows, rb, eng->format);
                ce = cudaMemcpyAsync(eng->h_out_raw[0], eng->d_out_raw[0], cnt * rb,
                                     cudaMemcpyDeviceToHost, eng->streams[0]);
            }
        }
        if (!fully_vram && ce == cudaSuccess) {
            for (size_t i = 0; i < cnt; ++i) {
                const uint64_t r = row_ids[off + i];
                if (r >= eng->vram_rows && r < eng->total_rows) {
                    std::memcpy(out_raw + (off + i) * rb, eng->host_tail + (r - eng->vram_rows) * rb, rb);
                }
            }
        }
        if (ce == cudaSuccess) ce = cudaStreamSynchronize(eng->streams[0]);
        if (ce != cudaSuccess) { set_cuda_err(err_buf, err_cap, "gather_raw", ce); return 0; }

        if (fully_vram) {
            std::memcpy(out_raw + off * rb, eng->h_out_raw[0], cnt * rb);
        } else {
            for (size_t i = 0; i < cnt; ++i) {
                const uint64_t r = row_ids[off + i];
                if (r < eng->vram_rows || r >= eng->total_rows) {
                    std::memcpy(out_raw + (off + i) * rb, eng->h_out_raw[0] + i * rb, rb);
                }
            }
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    eng->gather_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    eng->gather_calls += 1;
    eng->gather_rows  += n_rows_req;
    return 1;
}

int strata_ple_cuda_host_locked(const void* handle) {
    const auto* eng = static_cast<const CudaPleEngine*>(handle);
    return eng && (!eng->host_rows || eng->host_tail_locked);
}

void strata_ple_cuda_get_stats(const void* handle, StrataPleCudaStats* out) {
    if (!out) return;
    std::memset(out, 0, sizeof(*out));
    if (!handle) return;
    const auto* eng = static_cast<const CudaPleEngine*>(handle);
    out->total_rows   = eng->total_rows;
    out->vram_rows    = eng->vram_rows;
    out->host_rows    = eng->host_rows;
    out->vram_bytes   = eng->vram_bytes;
    out->host_bytes   = eng->host_bytes;
    out->gather_calls = eng->gather_calls;
    out->gather_rows  = eng->gather_rows;
    out->upload_ms    = eng->upload_ms;
    out->gather_ms    = eng->gather_ms;
    out->device_index = eng->device_index;
    out->format       = eng->format;
    out->head_dim     = eng->head_dim;
    out->row_bytes    = eng->row_bytes;
    std::memcpy(out->device_name, eng->device_name, sizeof(out->device_name));
}

void strata_ple_cuda_close(void* handle) {
    if (!handle) return;
    delete static_cast<CudaPleEngine*>(handle);
}

} // extern "C"
