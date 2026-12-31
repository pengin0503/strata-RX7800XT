#pragma once

#include "cuda_ffn_sm86.hpp"
#include "ampere_ffn_experiments.hpp"
#include "hetero_execution_cost.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <xmmintrin.h>

namespace strata::kfd::cuda_ffn {

// Kernel row/column indices use signed 32-bit arithmetic; CUDA repackers
// use grid.y=K/256 and several batched projections use grid.y=M. Reject
// impossible geometry before allocation or narrowing.
[[nodiscard]] constexpr bool valid_cuda_ffn_geometry(uint32_t layers,int32_t h,int32_t i,int32_t batch) noexcept {
    return layers&&h>0&&i>0&&batch>0&&
        hetero::cuda_ffn_axis_valid(uint32_t(h),uint32_t(batch))&&
        hetero::cuda_ffn_axis_valid(uint32_t(i),uint32_t(batch));
}
[[nodiscard]] constexpr bool valid_cuda_ffn_host_rows(int32_t rows,int32_t width,size_t elem) noexcept {
    return rows>0&&width>0&&elem&&uint64_t(rows)*uint64_t(width)<=
        uint64_t(std::numeric_limits<ptrdiff_t>::max())/elem;
}

// An enqueue/fence failure may leave DMA or work on more than one stream.
// Do not reuse any staging slot until destroy/init, even on a recoverable
// CUDA error. A validation-only rejection never begins an attempt.
class ExecutionFaultLatch {
    std::atomic<bool> failed_{false};
public:
    [[nodiscard]] bool ready() const noexcept {return !failed_.load(std::memory_order_acquire);}
    void poison() noexcept {failed_.store(true,std::memory_order_release);}
    void reset() noexcept {failed_.store(false,std::memory_order_release);}
};
class ExecutionAttempt {
    ExecutionFaultLatch& latch_;
    bool complete_{false};
public:
    explicit ExecutionAttempt(ExecutionFaultLatch& latch) noexcept:latch_(latch){}
    ~ExecutionAttempt(){if(!complete_)latch_.poison();}
    ExecutionAttempt(const ExecutionAttempt&)=delete;
    void complete() noexcept {complete_=true;}
};


// Source pointer displacement must be representable as ptrdiff_t, not
// merely size_t. Validate the whole original GGUF row-strided slice before
// allocating any device weights or touching the first staging row.
[[nodiscard]] constexpr bool weight_upload_span_valid(uint64_t rows,uint64_t row_bytes,uint64_t stride) noexcept {
    constexpr uint64_t limit=uint64_t(std::numeric_limits<ptrdiff_t>::max());
    if(!rows||!row_bytes||row_bytes>limit)return false;
    if(!stride)stride=row_bytes;
    return stride>=row_bytes && rows-1<=(limit-row_bytes)/stride;
}
[[nodiscard]] constexpr bool ffn_upload_resident_fits(uint64_t resident,uint64_t gate,uint64_t up,
                                                       uint64_t down,uint64_t extra) noexcept {
    for(uint64_t b:{gate,up,down,extra}) {
        if(b>UINT64_MAX-resident)return false;
        resident+=b;
    }
    return true;
}

// Optional continuation keeps the same two pinned host slot owners across
// matrices; the caller's one ordered compute stream serializes device scratch.
// Without a continuation the original single-matrix recipe is unchanged.
struct WeightUploadSlots {
    int next{};
    bool pending[2]{};
};
template<class Wait, class Submit>
[[nodiscard]] bool stage_weight_upload(uint8_t* slots, size_t capacity, const uint8_t* src,
                                       size_t rows, size_t row_bytes, size_t stride,
                                       Wait wait, Submit submit, size_t row_group=1,
                                       WeightUploadSlots* continuation=nullptr) {
    constexpr auto limit=uint64_t(std::numeric_limits<ptrdiff_t>::max());
    if(!slots||!src||!row_group||!rows||rows%row_group||
       row_bytes>capacity||capacity>limit/2||!weight_upload_span_valid(rows,row_bytes,stride))return false;
    if(!stride)stride=row_bytes;
    // Tile8 cannot span a submission boundary; also keep the exact original
    // row-granular path for existing callers.
    const size_t per_slot=(capacity/row_bytes/row_group)*row_group;
    if(!per_slot)return false;
    WeightUploadSlots local{};
    auto& state=continuation?*continuation:local;
    if(state.next<0||state.next>1)return false;
    for(size_t first=0;first<rows;) {
        const int s=state.next;
        if(state.pending[s]) {
            if(!wait(s))return false;
            state.pending[s]=false;
        }
        const size_t count=std::min(per_slot,rows-first);
        uint8_t* dst=slots+s*capacity;
        if(stride==row_bytes)std::memcpy(dst,src+first*stride,count*row_bytes);
        else copy_weight_rows(dst,src+first*stride,count,row_bytes,stride);
        if(!submit(s,dst,first*row_bytes,count*row_bytes))return false;
        state.pending[s]=true;
        state.next^=1;
        first+=count;
    }
    return true;
}

#ifdef __CUDACC__
#define STRATA_MMA_HD __host__ __device__
#else
#define STRATA_MMA_HD
#endif

// Combine Q5_K's fifth bit with all four nibbles at once. For Q4_K
// direct constant shifts avoid materializing a masked word on SM86.
template<bool Q5>
struct Tile8Codes {
    uint32_t bits;
    unsigned shift;

    STRATA_MMA_HD constexpr Tile8Codes(uint32_t lo, uint32_t hi, unsigned plane) noexcept
        : bits(lo), shift((plane & 1u) * 4) {
        if constexpr (Q5)
            bits = ((lo >> shift) & 0x0f0f0f0fu) | (((hi >> plane) & 0x01010101u) << 4);
    }
    STRATA_MMA_HD constexpr uint32_t operator[](unsigned i) const noexcept {
        if constexpr (Q5) return (bits >> (8 * i)) & 255u;
        return (bits >> (8 * i + shift)) & 15u;
    }
};

// Row-native scale staging: eight consecutive quant scale values from
// each of four rows per warp. XOR swizzle is bijective in the 16 x 8
// shared tile, avoids write bank conflicts and separates the eight
// consumer row groups for each fixed quant block.
struct Iq3ScaleTileLayout {
    STRATA_MMA_HD static constexpr int row_thread(int tid) noexcept {return tid>>3;}
    STRATA_MMA_HD static constexpr int block_thread(int tid) noexcept {return tid&7;}
    STRATA_MMA_HD static constexpr int shared_slot(int block,int row) noexcept {
        return row*8+(block^(row&7));
    }
    STRATA_MMA_HD static constexpr size_t global_index(int row,int block,int blocks) noexcept {
        return static_cast<size_t>(row)*blocks+block;
    }
};

// Four adjacent m16n8 fragments per CTA. Each lane owns two consecutive
// columns in each of two rows. Host tests exhaust the same address mapping.
struct MmaOutput {
    STRATA_MMA_HD static constexpr int row(int tid, int mt, int half_tile) noexcept {
        return mt * 16 + ((tid >> 2) & 7) + half_tile * 8;
    }
    STRATA_MMA_HD static constexpr int column(int tid) noexcept {
        return (tid >> 5) * 8 + (tid & 3) * 2;
    }
    STRATA_MMA_HD static constexpr int shared_column(int row, int col) noexcept {
        return col ^ ((row & 3) << 3);
    }
#undef STRATA_MMA_HD
};

// The graph owns fixed pointers and a fixed kernel layout for one layer.
struct I8ReplayShape {
    int32_t rows{};
    bool out_f16{}, row_scales{};

    [[nodiscard]] constexpr bool matches(int32_t m, bool fp16, bool keep_rows, bool profile) const noexcept {
        return !profile && rows > 0 && rows == m && out_f16 == fp16 && row_scales == keep_rows;
    }
    [[nodiscard]] static constexpr int32_t secondary_rows(int32_t primary,bool enabled) noexcept {
        return enabled && primary>1 ? 1 : 0;
    }
    [[nodiscard]] static constexpr bool secondary_eligible(const I8ReplayShape& primary,const I8ReplayShape& secondary,
        int32_t m,bool fp16,bool keep_rows,bool profile,bool direct) noexcept {
        return !direct && primary.rows>1 && secondary.matches(m,fp16,keep_rows,profile);
    }
    // -1 means the exact, ordinary enqueue recipe; never replay a graph
    // with different row count, scale layout, precision or profiling needs.
    [[nodiscard]] static constexpr int select(const I8ReplayShape& primary,bool primary_ready,
        const I8ReplayShape& secondary,bool secondary_ready,int32_t m,bool fp16,bool keep_rows,
        bool profile,bool direct) noexcept {
        if(direct)return -1;
        if(primary_ready && primary.matches(m,fp16,keep_rows,profile))return 0;
        return secondary_ready && secondary_eligible(primary,secondary,m,fp16,keep_rows,profile,direct)?1:-1;
    }
};

// One pinned H2D payload per chunk. H is a multiple of 256, so the scale
// array following the live rows stays aligned even for a one-row tail.
struct I8RelayChunk {
    int32_t rows, width;

    [[nodiscard]] size_t elements() const noexcept { return static_cast<size_t>(rows) * width; }
    [[nodiscard]] size_t bytes() const noexcept { return elements() + (elements() >> 5) * sizeof(float); }
    [[nodiscard]] float* scales(int8_t* data) const noexcept {
        return reinterpret_cast<float*>(data + elements());
    }

    // Existing K-quant dequantizers consume row-major scales directly. IQ3
    // uses block-major unless its native row-scale candidate is admitted.
    static constexpr bool keep_rows_for(uint32_t gate,uint32_t up,bool native_rows=false) noexcept {
        const auto gf=ffn_quant::format(gate),uf=ffn_quant::format(up);
        return (gf.uses_fp16() && uf.uses_fp16()) ||
               (native_rows && (gf.uses_i8() || uf.uses_i8()) && gf.bytes && uf.bytes);
    }
    static constexpr bool row_native_eligible(int rows,bool input_row_major,uint32_t gate,uint32_t up) noexcept {
        return rows>1 && input_row_major && (ffn_quant::format(gate).uses_i8() || ffn_quant::format(up).uses_i8());
    }

    [[nodiscard]] bool stage(int8_t* dst, const int8_t* x, const float* sc,
                             int32_t total_rows, int32_t first, bool row_major,
                             uint32_t gate, uint32_t up, bool native_rows=false) const noexcept {
        const int blocks = width >> 5;
        const size_t scale_bytes = (elements() >> 5) * sizeof(float);
        std::memcpy(dst, x + static_cast<size_t>(first) * width, elements());
        float* out = scales(dst);
        if (!row_major) {
            if (rows == total_rows) {
                std::memcpy(out, sc, scale_bytes);
            } else {
                for (int b = 0; b < blocks; ++b)
                    std::memcpy(out + b * rows, sc + static_cast<size_t>(b) * total_rows + first,
                                rows * sizeof(float));
            }
            return false;
        }
        sc += static_cast<size_t>(first) * blocks;
        const bool keep_rows = keep_rows_for(gate,up,native_rows && rows>1);
        if (keep_rows || rows == 1) {
            std::memcpy(out, sc, scale_bytes);
            return keep_rows;
        }
        // Four adjacent rows per store. Width / 32 is a multiple of eight.
        int r = 0;
        for (; r + 4 <= rows; r += 4) {
            for (int b = 0; b < blocks; b += 4) {
                const float* p = sc + r * blocks + b;
                __m128 a = _mm_loadu_ps(p);
                __m128 c = _mm_loadu_ps(p + blocks);
                __m128 d = _mm_loadu_ps(p + 2 * blocks);
                __m128 e = _mm_loadu_ps(p + 3 * blocks);
                _MM_TRANSPOSE4_PS(a, c, d, e);
                float* q = out + b * rows + r;
                _mm_storeu_ps(q, a);
                _mm_storeu_ps(q + rows, c);
                _mm_storeu_ps(q + 2 * rows, d);
                _mm_storeu_ps(q + 3 * rows, e);
            }
        }
        for (; r < rows; ++r)
            for (int b = 0; b < blocks; ++b) out[b * rows + r] = sc[r * blocks + b];
        return false;
    }
};

} // namespace strata::kfd::cuda_ffn
