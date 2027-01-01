#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <cstring>
#include <string_view>
#include "strata/core/hetero_link_cost.hpp"

namespace strata::kfd::hetero {
using strata::core::HeteroTransferProfile;
using strata::core::HeteroWireCost;

// An argmax identity must belong to its physical vocabulary slice.
// Use raw float bits for NaN rejection (safe even with fast-math).
[[nodiscard]] inline bool valid_hetero_lm_pair(float value,int32_t idx,int32_t first,int32_t count) noexcept {
    uint32_t bits=0;std::memcpy(&bits,&value,sizeof(bits));
    return (bits&0x7fffffffu)<=0x7f800000u&&first>=0&&count>0&&
        count-1<=std::numeric_limits<int32_t>::max()-first&&
        idx>=first&&uint32_t(idx-first)<uint32_t(count);
}
[[nodiscard]] constexpr bool nv_wins_hetero_lm(float nv,int32_t ni,float amd,int32_t ai) noexcept {
    return nv>amd||(nv==amd&&ni<ai);
}


// Shared CUDA kernel admission. Tile8 repackers use grid.y=width/256;
// activation kernels use signed M*width indexing. A capacity-only plan
// cannot advertise a split that the real CUDA entry must later reject.
inline constexpr uint32_t cuda_ffn_axis_max_blocks(uint32_t batch) noexcept {
    return batch&&batch<=65535?
        std::min<uint32_t>(65535,uint32_t(std::numeric_limits<int32_t>::max())/batch/256):0;
}
inline constexpr bool cuda_ffn_axis_valid(uint32_t width,uint32_t batch) noexcept {
    return width&&width%256==0&&width/256<=cuda_ffn_axis_max_blocks(batch);
}

// This is the native search window, not a generic model admission rule.
[[nodiscard]] constexpr uint32_t max_split_blocks(uint32_t total,uint32_t cuda_cap) noexcept {
    return total>4 ? std::min(total-4,cuda_cap) : 0;
}
// Shared preflight for native relay only (not external layer splitting).
inline constexpr uint64_t kCudaUploadSlotBytes = 4u << 20;
inline constexpr int32_t kCudaFfnBatch = 64;
// Explicit options, not unbounded tuning. A shorter actual prefill horizon
// automatically selects the largest useful supported batch within the cap.
[[nodiscard]] constexpr int32_t requested_cuda_relay_batch(const char* flag) noexcept {
    if(!flag||!*flag)return kCudaFfnBatch;
    const std::string_view s(flag);
    return s=="64"?64:s=="128"?128:s=="256"?256:0;
}
[[nodiscard]] constexpr int32_t effective_cuda_relay_batch(int32_t requested,int32_t max_pf) noexcept {
    if((requested!=64&&requested!=128&&requested!=256)||max_pf<=0)return 0;
    return requested==256&&max_pf>=256?256:requested>=128&&max_pf>=128?128:64;
}
// The compact scratch lifetime is independent of row count, but the
// wide native relay must explicitly qualify the previously unmeasured
// 128/256 rows. Standalone callers keep the old <=64 admission.
[[nodiscard]] constexpr bool select_cuda_compact_scratch(int32_t batch,bool requested,
                                                         bool wide_requested,bool preserve_tail) noexcept {
    return requested&&batch>0&&(batch<=kCudaFfnBatch||
        (wide_requested&&preserve_tail&&(batch==128||batch==256)));
}
struct CudaRelayChunk {
    int32_t offset{},rows{};
};
// Only complete legacy 64-row tiles may be merged. Preserve a final
// <64-row piece as a separate call, including the scalar M=1 path, and
// preserve the historical explicit standalone batching unless requested.
struct CudaRelayChunkPlan {
    int32_t rows{},batch{};
    bool preserve_tail{};
    constexpr CudaRelayChunkPlan(int32_t m,int32_t b,bool preserve) noexcept:rows(m),batch(b),preserve_tail(preserve){}
    [[nodiscard]] constexpr bool valid() const noexcept {
        return rows>0&&batch>0&&(!preserve_tail||batch==128||batch==256);
    }
    [[nodiscard]] constexpr bool merge() const noexcept {
        return preserve_tail&&batch>kCudaFfnBatch&&rows>kCudaFfnBatch;
    }
    [[nodiscard]] constexpr int32_t full_rows() const noexcept {
        return merge()?(rows/kCudaFfnBatch)*kCudaFfnBatch:rows;
    }
    [[nodiscard]] constexpr int32_t full_chunks() const noexcept {
        return valid()?1+(full_rows()-1)/batch:0;
    }
    [[nodiscard]] constexpr int32_t count() const noexcept {
        return valid()?full_chunks()+int32_t(full_rows()<rows):0;
    }
    [[nodiscard]] constexpr CudaRelayChunk chunk(int32_t i) const noexcept {
        if(i<0||i>=count())return {};
        const int32_t full=full_rows();
        if(i==full_chunks())return {full,rows-full};
        const int32_t offset=i*batch;
        return {offset,std::min(batch,full-offset)};
    }
};

inline constexpr int32_t kCudaLmMaxRows = 32;
inline constexpr int32_t kCudaLmChunkRows = 4096;
// Whole Tile8 groups; the optional pipelined path owns one device stage
// and two pinned host slots only when a second chunk exists.
struct CudaLmUploadLayout {
    uint64_t slot_bytes{};
    uint32_t slots{};
    [[nodiscard]] constexpr bool valid() const noexcept {return slot_bytes && slots;}
    [[nodiscard]] constexpr uint64_t host_bytes() const noexcept {return slot_bytes*slots;}
    [[nodiscard]] constexpr uint64_t device_bytes() const noexcept {return slot_bytes;}
    static constexpr CudaLmUploadLayout make(uint32_t vocab,uint64_t row,bool pipe) noexcept {
        if(!vocab||vocab%32||!row||row>uint64_t(std::numeric_limits<ptrdiff_t>::max())/vocab)return {};
        const uint64_t nominal=uint64_t{std::min<uint32_t>(vocab,kCudaLmChunkRows)}*row;
        if(!pipe)return {nominal,1};
        const uint64_t group=8*row; // row*vocab already checked; vocab>=32
        // The DMA preference is not a wire-format boundary. Fit one whole
        // Tile8 group even when an otherwise legal wide row exceeds it.
        const uint64_t cap=std::max(group,std::min<uint64_t>(nominal,kCudaUploadSlotBytes));
        const uint64_t slot=cap/group*group;
        return {slot,uint64_t{vocab}*row>slot?2u:1u};
    }
};
// Binding is serialized before worker start, or explicitly fenced on rebind.
// A lease is not ownership: lack of either existing stage falls back to
// allocating that plane, independently. Never free another owner's pointer.
struct CudaLmStageLease {
    bool pin_borrowed{},device_borrowed{};
    uint64_t extra_pin{},extra_device{};
    static constexpr CudaLmStageLease make(CudaLmUploadLayout layout,bool allow,
                                           uint64_t pin,uint64_t device) noexcept {
        if(!layout.valid())return {};
        const bool h=allow&&pin>=layout.host_bytes(),d=allow&&device>=layout.device_bytes();
        return {h,d,h?0:layout.host_bytes(),d?0:layout.device_bytes()};
    }
};

[[nodiscard]] constexpr uint64_t cuda_lm_live_device_bytes(uint32_t hidden,uint32_t vocab_nv) noexcept {
    return uint64_t{kCudaLmMaxRows}*(2ull*hidden+8ull+uint64_t{vocab_nv/32}*8);
}

// Intermediate activation ownership is exclusive on stream_comp. INT8 and
// FP32 scales are contiguous in one view; FP16 views the same scratch.
struct CudaFfnIntermediateLayout {
    uint32_t rows{}, width{};
    [[nodiscard]] constexpr uint64_t i8_bytes() const noexcept { return uint64_t{rows}*width; }
    [[nodiscard]] constexpr uint64_t scales_bytes() const noexcept { return uint64_t{rows}*(width/32)*4; }
    [[nodiscard]] constexpr uint64_t fp16_bytes() const noexcept { return 2*i8_bytes(); }
    [[nodiscard]] constexpr uint64_t gu_bytes() const noexcept { return 4*i8_bytes(); }
    [[nodiscard]] constexpr uint64_t compact_bytes() const noexcept {
        return std::max(i8_bytes()+scales_bytes(), fp16_bytes());
    }
    [[nodiscard]] constexpr uint64_t total_bytes(bool compact, bool generic_gu) const noexcept {
        if(!cuda_ffn_axis_valid(width,rows))return UINT64_MAX;
        return (compact ? compact_bytes() : i8_bytes()+scales_bytes()+fp16_bytes()) +
               ((!compact || generic_gu) ? 2*gu_bytes() : 0);
    }
};
struct HeteroExecutionShape {
    uint32_t hidden{}, layers{}, cuda_batch{};
    bool compact_scratch{false}, generic_gu{true}, lm_upload_pipe{false};
    HeteroTransferProfile transfer{};
    // Decode planning only. Largest physical Gate/Up/Down CUDA slice at k=1.
    // Zero = geometry not supplied: do not claim ownership of any FFN stage.
    uint64_t max_role_bytes_per_block{};
    bool borrow_lm_stage{};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return layers&&layers<=64&&cuda_ffn_axis_valid(hidden,cuda_batch)&&
               (cuda_batch<=64||cuda_batch==128||cuda_batch==256);
    }
    [[nodiscard]] constexpr uint32_t max_nv_blocks() const noexcept {
        return valid()?cuda_ffn_axis_max_blocks(cuda_batch):0;
    }
    static constexpr uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
        return b && a > std::numeric_limits<uint64_t>::max() / b
            ? std::numeric_limits<uint64_t>::max() : a*b;
    }
    static constexpr uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
        return a > std::numeric_limits<uint64_t>::max() - b
            ? std::numeric_limits<uint64_t>::max() : a+b;
    }
    [[nodiscard]] constexpr int32_t cuda_chunks(uint32_t rows) const noexcept {
        return valid()&&rows<=uint32_t(std::numeric_limits<int32_t>::max())?
            CudaRelayChunkPlan(int32_t(rows),int32_t(cuda_batch),cuda_batch>64).count():0;
    }
    [[nodiscard]] constexpr uint64_t relay_bytes(uint32_t rows, bool fp16_return) const noexcept {
        if (!valid()) return 0;
        const uint64_t h = hidden;
        return sat_mul(sat_mul(rows, layers), h + h/8 + h*(fp16_return ? 2 : 4));
    }
    [[nodiscard]] constexpr uint64_t cuda_scratch_bytes(uint32_t i_nv) const noexcept {
        // Two input/output slots each hold i8+f32 scales, fp16 input,
        // FP32 and FP16 output; intermediate has i8+scales, fp16 and g/u FP32.
        if(!valid()||!cuda_ffn_axis_valid(i_nv,cuda_batch))return UINT64_MAX;
        const uint64_t h = hidden;
        return uint64_t{cuda_batch} * 2*(h + h/8 + 2*h + 4*h + 2*h) +
               CudaFfnIntermediateLayout{cuda_batch,i_nv}.total_bytes(compact_scratch,generic_gu);
    }
    [[nodiscard]] constexpr uint64_t cuda_reserve(uint32_t i_nv) const noexcept {
        // Preserve measured legacy reserve unless concrete allocations exceed it.
        // Driver/allocator/graph overhead is still a margin, not an allocation guarantee.
        return std::max<uint64_t>(384ull << 20,
            sat_add((192ull << 20)+kCudaUploadSlotBytes,cuda_scratch_bytes(i_nv)));
    }
    [[nodiscard]] constexpr uint64_t cuda_host_bytes() const noexcept {
        if (!valid()) return 0;
        const uint64_t h = hidden;
        return 2*kCudaUploadSlotBytes + uint64_t{cuda_batch} * 2*(h+h/8+2*h+4*h+2*h);
    }
    [[nodiscard]] constexpr CudaLmStageLease lm_lease(CudaLmUploadLayout layout,uint32_t k) const noexcept {
        const bool known=borrow_lm_stage && max_role_bytes_per_block && k && k<=max_nv_blocks();
        return CudaLmStageLease::make(layout,known,2*kCudaUploadSlotBytes,
            std::min(kCudaUploadSlotBytes,sat_mul(k,max_role_bytes_per_block)));
    }
    [[nodiscard]] constexpr uint64_t lm_host_bytes(uint32_t vocab_nv, uint64_t row_bytes,uint32_t k=0) const noexcept {
        if (!valid() || !vocab_nv) return 0;
        const auto upload=CudaLmUploadLayout::make(vocab_nv,row_bytes,lm_upload_pipe);
        if(!upload.valid())return UINT64_MAX;
        return sat_add(uint64_t{kCudaLmMaxRows}*(2ull*hidden + 8),lm_lease(upload,k).extra_pin);
    }
    [[nodiscard]] constexpr uint64_t lm_device_extra_bytes(uint32_t vocab_nv, uint64_t row_bytes,uint32_t k=0) const noexcept {
        if(!valid() || !vocab_nv)return 0;
        const auto upload=CudaLmUploadLayout::make(vocab_nv,row_bytes,lm_upload_pipe);
        if(!upload.valid())return UINT64_MAX;
        return sat_add(cuda_lm_live_device_bytes(hidden,vocab_nv),lm_lease(upload,k).extra_device);
    }
    // The real batched I8 relay copies the packed input (weights + scale
    // plane) and output once per chunk; no assumed direct GPU-to-GPU path.
    [[nodiscard]] constexpr HeteroWireCost ffn_wire_cost(uint32_t mirror_rows,uint32_t copied_rows,
                                                            uint32_t read_rows,bool fp16_return) const noexcept {
        const int32_t chunks=cuda_chunks(copied_rows);
        if(!chunks||!mirror_rows||!read_rows||copied_rows>mirror_rows)return {};
        const auto bytes=[&](uint32_t rows,uint64_t row){return sat_mul(sat_mul(rows,layers),row);};
        const uint64_t packed=uint64_t(hidden)+hidden/8;
        const uint64_t output=uint64_t(hidden)*(fp16_return?2:4);
        const uint64_t nh=bytes(copied_rows,packed),nd=bytes(copied_rows,output);
        const uint64_t ad=bytes(mirror_rows,packed),ah=bytes(read_rows,output);
        const uint64_t calls=sat_mul(layers,uint32_t(chunks));
        return {nh,nd,ad,ah,calls,calls,layers,std::max({nh,nd,ad,ah,calls})!=UINT64_MAX};
    }
    [[nodiscard]] constexpr HeteroWireCost wire_cost(uint32_t rows, bool fp16_return) const noexcept {
        return ffn_wire_cost(rows,rows,rows,fp16_return);
    }
    // LM head's F16 activation goes AMD->host->NV; only the argmax pair
    // (float+int) returns to the host, not the full vocabulary logits.
    [[nodiscard]] constexpr HeteroWireCost lm_wire_cost(uint32_t rows=1) const noexcept {
        if(!valid()||!rows)return {};
        const uint64_t x=sat_mul(sat_mul(rows,hidden),2);
        const uint64_t y=sat_mul(rows,8);
        const uint64_t chunks=1+(rows-1)/kCudaLmMaxRows;
        return {x,y,x,0,chunks,chunks,chunks,x!=UINT64_MAX&&y!=UINT64_MAX};
    }
    [[nodiscard]] constexpr HeteroWireCost lm_job_wire_cost(uint32_t mirror_rows,uint32_t copied_rows) const noexcept {
        if(!mirror_rows || copied_rows>mirror_rows || copied_rows>kCudaLmMaxRows)return {};
        auto w=lm_wire_cost(copied_rows);
        w.amd_d2h_bytes=sat_mul(sat_mul(mirror_rows,hidden),2);
        w.valid=w.valid&&w.amd_d2h_bytes!=UINT64_MAX;
        return w;
    }
    // Legacy measured-rate estimate remains unchanged unless explicitly
    // requesting directional modeling; no claim about link overlap.
    [[nodiscard]] constexpr bool profile_usable() const noexcept { return transfer.enabled&&transfer.valid(); }
    [[nodiscard]] constexpr double relay_ms(uint32_t rows, bool fp16_return) const noexcept {
        if(profile_usable())return wire_cost(rows,fp16_return).ms(transfer);
        return double(relay_bytes(rows, fp16_return)) / 3.19e6;
    }
    [[nodiscard]] constexpr double amd_weight_bw() const noexcept {
        return profile_usable() ? transfer.amd_memory_gbs*1e9 : 624e9;
    }
    [[nodiscard]] constexpr double nv_weight_bw() const noexcept {
        return profile_usable() ? transfer.nv_memory_gbs*1e9 : 360e9;
    }
    [[nodiscard]] constexpr double lm_wire_seconds() const noexcept {
        return profile_usable() ? lm_job_wire_cost(1,1).ms(transfer)*1e-3 : (2.0*hidden+8.0)/3.19e9;
    }
    [[nodiscard]] constexpr uint32_t decode_seed(uint32_t blocks, uint64_t ffn_bytes) const noexcept {
        if (!blocks || !ffn_bytes || !valid()) return 0;
        // AR memory-only roofline: min max(AMD weight read, NV weight read +
        // two serialized relay copies). No claim about overlap, compute or MT.
        const double amd_bw=amd_weight_bw(), nv_bw=nv_weight_bw();
        const double total = double(ffn_bytes);
        const double share = (total/amd_bw - relay_ms(1, false)/1000.0)
                             / (total/amd_bw + total/nv_bw);
        if (share <= 0) return 0;
        return static_cast<uint32_t>(std::min(1.0, share)*blocks + 0.5);
    }
};

} // namespace strata::kfd::hetero
