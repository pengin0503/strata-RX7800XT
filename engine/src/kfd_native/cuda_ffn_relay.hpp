#pragma once

#include "cuda_ffn_sm86.hpp"
#include "ffn_execution_plan.hpp"
#include "ampere_ffn_experiments.hpp"
#include "hetero_execution_cost.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <limits>
#include <xmmintrin.h>
#include <immintrin.h>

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

// Pure bitwise scale transpose; the legacy SSE order stays the default
// for small/irregular matrices. Large planes benefit from contiguous
// destination-column writes, rather than cycling through cache lines.
inline void transpose_relay_scales_sse(float* out,const float* src,int rows,int blocks) noexcept {
    int r=0;
    for(;r+4<=rows;r+=4) {
        int b=0;
        for(;b+4<=blocks;b+=4) {
            const float* p=src+size_t(r)*blocks+b;
            __m128 a=_mm_loadu_ps(p),c=_mm_loadu_ps(p+blocks);
            __m128 d=_mm_loadu_ps(p+2*blocks),e=_mm_loadu_ps(p+3*blocks);
            _MM_TRANSPOSE4_PS(a,c,d,e);
            float* q=out+size_t(b)*rows+r;
            _mm_storeu_ps(q,a);_mm_storeu_ps(q+rows,c);
            _mm_storeu_ps(q+2*rows,d);_mm_storeu_ps(q+3*rows,e);
        }
        for(;b<blocks;++b)for(int j=0;j<4;++j)
            std::memcpy(out+size_t(b)*rows+r+j,src+size_t(r+j)*blocks+b,sizeof(float));
    }
    for(;r<rows;++r)for(int b=0;b<blocks;++b)
        std::memcpy(out+size_t(b)*rows+r,src+size_t(r)*blocks+b,sizeof(float));
}
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
__attribute__((target("avx2")))
inline void transpose_relay_scales_avx2(float* out,const float* src,int rows,int blocks) noexcept {
    int b=0;
    for(;b+8<=blocks;b+=8) {
        int r=0;
        for(;r+8<=rows;r+=8) {
            const float* p=src+size_t(r)*blocks+b;
            __m256 a0=_mm256_loadu_ps(p),a1=_mm256_loadu_ps(p+blocks);
            __m256 a2=_mm256_loadu_ps(p+2*blocks),a3=_mm256_loadu_ps(p+3*blocks);
            __m256 a4=_mm256_loadu_ps(p+4*blocks),a5=_mm256_loadu_ps(p+5*blocks);
            __m256 a6=_mm256_loadu_ps(p+6*blocks),a7=_mm256_loadu_ps(p+7*blocks);
            auto t0=_mm256_unpacklo_ps(a0,a1),t1=_mm256_unpackhi_ps(a0,a1);
            auto t2=_mm256_unpacklo_ps(a2,a3),t3=_mm256_unpackhi_ps(a2,a3);
            auto t4=_mm256_unpacklo_ps(a4,a5),t5=_mm256_unpackhi_ps(a4,a5);
            auto t6=_mm256_unpacklo_ps(a6,a7),t7=_mm256_unpackhi_ps(a6,a7);
            auto s0=_mm256_shuffle_ps(t0,t2,0x44),s1=_mm256_shuffle_ps(t0,t2,0xee);
            auto s2=_mm256_shuffle_ps(t1,t3,0x44),s3=_mm256_shuffle_ps(t1,t3,0xee);
            auto s4=_mm256_shuffle_ps(t4,t6,0x44),s5=_mm256_shuffle_ps(t4,t6,0xee);
            auto s6=_mm256_shuffle_ps(t5,t7,0x44),s7=_mm256_shuffle_ps(t5,t7,0xee);
            float* q=out+size_t(b)*rows+r;
            _mm256_storeu_ps(q,_mm256_permute2f128_ps(s0,s4,0x20));
            _mm256_storeu_ps(q+rows,_mm256_permute2f128_ps(s1,s5,0x20));
            _mm256_storeu_ps(q+2*rows,_mm256_permute2f128_ps(s2,s6,0x20));
            _mm256_storeu_ps(q+3*rows,_mm256_permute2f128_ps(s3,s7,0x20));
            _mm256_storeu_ps(q+4*rows,_mm256_permute2f128_ps(s0,s4,0x31));
            _mm256_storeu_ps(q+5*rows,_mm256_permute2f128_ps(s1,s5,0x31));
            _mm256_storeu_ps(q+6*rows,_mm256_permute2f128_ps(s2,s6,0x31));
            _mm256_storeu_ps(q+7*rows,_mm256_permute2f128_ps(s3,s7,0x31));
        }
        // Exact short tails, including odd speculative/live row counts.
        for(;r<rows;++r)for(int j=0;j<8;++j)
            std::memcpy(out+size_t(b+j)*rows+r,src+size_t(r)*blocks+b+j,sizeof(float));
    }
    for(;b<blocks;++b)for(int r=0;r<rows;++r)
        std::memcpy(out+size_t(b)*rows+r,src+size_t(r)*blocks+b,sizeof(float));
}
#endif
inline void transpose_relay_scales(float* out,const float* src,int rows,int blocks) noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
    static const bool avx2=__builtin_cpu_supports("avx2");
    // Avoid the AVX2 path for cases where the paired host trials did
    // not show consistent improvement (mid-sized or narrow tall planes).
    const bool wide_tile=rows>=64&&blocks>=128;
    const bool short_tile=rows==8||rows==16;
    if((wide_tile||short_tile)&&!(rows&7)&&!(blocks&7)&&blocks>=8&&avx2) {
        transpose_relay_scales_avx2(out,src,rows,blocks);return;
    }
#endif
    transpose_relay_scales_sse(out,src,rows,blocks);
}

// The runtime already bound each layer's actual consumers when it
// uploaded its weights. Do not re-decode their wire IDs for every relay
// chunk or capture. Unknown wire pairs still use the legacy checked path.
struct RelayScalePolicy {
    ffn_plan::ActivationDemand gu{};
    bool native_rows{};
    [[nodiscard]] constexpr bool keep_rows(int32_t rows) const noexcept {
        return (gu.f16&&!gu.packed)||(native_rows&&rows>1&&gu.packed);
    }
    [[nodiscard]] constexpr bool eligible(int32_t rows,bool input_row_major) const noexcept {
        return rows>1&&input_row_major&&gu.packed;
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
        return stage_bound(dst,x,sc,total_rows,first,row_major,
            keep_rows_for(gate,up,native_rows&&rows>1));
    }
    [[nodiscard]] bool stage_bound(int8_t* dst,const int8_t* x,const float* sc,
        int32_t total_rows,int32_t first,bool row_major,bool keep_rows) const noexcept {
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
        if (keep_rows || rows == 1) {
            std::memcpy(out, sc, scale_bytes);
            return keep_rows;
        }
        transpose_relay_scales(out,sc,rows,blocks);
        return false;
    }
};

} // namespace strata::kfd::cuda_ffn
