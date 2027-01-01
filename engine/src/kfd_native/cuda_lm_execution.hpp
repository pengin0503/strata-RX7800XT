// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once
#include "hetero_execution_cost.hpp"
#include "ffn_quant_contract.hpp"

namespace strata::kfd::cuda_ffn {
// Physical Q6_K Tile8 weight slice -> row-wise (scaled logit, global id).
// Scalar FMA and batched half MMA are distinct numerical recipes. Graphs
// capture that same recipe, not interchangeable representations of a row.
struct CudaLmRun {
    uint32_t rows{},grid_y{};
    uint64_t h2d{},d2h{};
    bool scalar{};
    constexpr bool valid() const noexcept {return rows!=0;}
};
struct CudaLmSlice {
    int32_t hidden{},vocab{},first{},tiles{};
    uint64_t row_bytes{},weight_bytes{},device_bytes{};
    constexpr bool valid() const noexcept {return tiles>0;}
    static constexpr CudaLmSlice make(int32_t h,int32_t v,int32_t f) noexcept {
        if(h<=0||!hetero::cuda_ffn_axis_valid(uint32_t(h),1)||v<=0||v%32||f<0||
           f>INT32_MAX-(v-1))return {};
        const uint64_t row=uint64_t(h/256)*ffn_quant::format(ffn_quant::kGgmlQ6K).bytes;
        const uint64_t w=row*uint32_t(v);
        return {h,v,f,v/32,row,w,w+hetero::cuda_lm_live_device_bytes(h,v)};
    }
    constexpr CudaLmRun run(int32_t rows) const noexcept {
        if(!valid()||rows<=0||rows>hetero::kCudaLmMaxRows)return {};
        return {uint32_t(rows),uint32_t((rows+15)/16),uint64_t(rows)*hidden*2,uint64_t(rows)*8,rows==1};
    }
};
using hetero::CudaLmStageLease;
enum class CudaLmRoute : uint8_t {none, fixed_graph, observed_graph, direct_unrecorded, direct_capture_unavailable};
struct CudaLmReceipt {
    CudaLmSlice slice{};
    CudaLmRun run{};
    int32_t device{-1};
    CudaLmRoute route{CudaLmRoute::none};
    float output_scale{};
};
}
