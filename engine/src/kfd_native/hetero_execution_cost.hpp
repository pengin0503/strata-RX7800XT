#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::kfd::hetero {

// Shared preflight for native relay only (not external layer splitting).
inline constexpr uint64_t kCudaUploadSlotBytes = 4u << 20;
inline constexpr int32_t kCudaFfnBatch = 64;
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
        if(!vocab || vocab%32 || !row || row>UINT64_MAX/vocab)return {};
        const uint64_t nominal=uint64_t{std::min<uint32_t>(vocab,kCudaLmChunkRows)}*row;
        if(!pipe)return {nominal,1};
        const uint64_t cap=std::min<uint64_t>(nominal,kCudaUploadSlotBytes);
        if(row>cap/8)return {};
        const uint64_t group=8*row;
        const uint64_t slot=cap/group*group;
        return {slot,uint64_t{vocab}*row>slot?2u:1u};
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
        return (compact ? compact_bytes() : i8_bytes()+scales_bytes()+fp16_bytes()) +
               ((!compact || generic_gu) ? 2*gu_bytes() : 0);
    }
};
struct HeteroExecutionShape {
    uint32_t hidden{}, layers{}, cuda_batch{};
    bool compact_scratch{false}, generic_gu{true}, lm_upload_pipe{false};

    [[nodiscard]] constexpr bool valid() const noexcept {
        return hidden && hidden % 256 == 0 && layers && layers <= 64 &&
               cuda_batch && cuda_batch <= 64;
    }
    static constexpr uint64_t sat_mul(uint64_t a, uint64_t b) noexcept {
        return b && a > std::numeric_limits<uint64_t>::max() / b
            ? std::numeric_limits<uint64_t>::max() : a*b;
    }
    static constexpr uint64_t sat_add(uint64_t a, uint64_t b) noexcept {
        return a > std::numeric_limits<uint64_t>::max() - b
            ? std::numeric_limits<uint64_t>::max() : a+b;
    }
    [[nodiscard]] constexpr uint64_t relay_bytes(uint32_t rows, bool fp16_return) const noexcept {
        if (!valid()) return 0;
        const uint64_t h = hidden;
        return sat_mul(sat_mul(rows, layers), h + h/8 + h*(fp16_return ? 2 : 4));
    }
    [[nodiscard]] constexpr uint64_t cuda_scratch_bytes(uint32_t i_nv) const noexcept {
        // Two input/output slots each hold i8+f32 scales, fp16 input,
        // FP32 and FP16 output; intermediate has i8+scales, fp16 and g/u FP32.
        if (!valid()) return 0;
        const uint64_t h = hidden;
        return uint64_t{cuda_batch} * 2*(h + h/8 + 2*h + 4*h + 2*h) +
               CudaFfnIntermediateLayout{cuda_batch,i_nv}.total_bytes(compact_scratch,generic_gu);
    }
    [[nodiscard]] constexpr uint64_t cuda_reserve(uint32_t i_nv) const noexcept {
        // Preserve measured legacy reserve unless concrete allocations exceed it.
        // Driver/allocator/graph overhead is still a margin, not an allocation guarantee.
        return std::max<uint64_t>(384ull << 20,
                                  (192ull << 20) + kCudaUploadSlotBytes + cuda_scratch_bytes(i_nv));
    }
    [[nodiscard]] constexpr uint64_t cuda_host_bytes() const noexcept {
        if (!valid()) return 0;
        const uint64_t h = hidden;
        return 2*kCudaUploadSlotBytes + uint64_t{cuda_batch} * 2*(h+h/8+2*h+4*h+2*h);
    }
    [[nodiscard]] constexpr uint64_t lm_host_bytes(uint32_t vocab_nv, uint64_t row_bytes) const noexcept {
        if (!valid() || !vocab_nv) return 0;
        const auto upload=CudaLmUploadLayout::make(vocab_nv,row_bytes,lm_upload_pipe);
        if(!upload.valid())return UINT64_MAX;
        return sat_add(uint64_t{kCudaLmMaxRows}*(2ull*hidden + 8),upload.host_bytes());
    }
    [[nodiscard]] constexpr uint64_t lm_device_extra_bytes(uint32_t vocab_nv, uint64_t row_bytes) const noexcept {
        if(!valid() || !vocab_nv)return 0;
        const auto upload=CudaLmUploadLayout::make(vocab_nv,row_bytes,lm_upload_pipe);
        if(!upload.valid())return UINT64_MAX;
        return sat_add(cuda_lm_live_device_bytes(hidden,vocab_nv),upload.device_bytes());
    }
    // Optimistic serial wire-time estimate using measured stable Gen3 x4
    // host relay bandwidth (3.19 GB/s), not Gen4 or full-duplex peak claims.
    [[nodiscard]] constexpr double relay_ms(uint32_t rows, bool fp16_return) const noexcept {
        return double(relay_bytes(rows, fp16_return)) / 3.19e6;
    }
    [[nodiscard]] constexpr uint32_t decode_seed(uint32_t blocks, uint64_t ffn_bytes) const noexcept {
        if (!blocks || !ffn_bytes || !valid()) return 0;
        // AR memory-only roofline: min max(AMD weight read, NV weight read +
        // two serialized relay copies). No claim about overlap, compute or MT.
        constexpr double amd_bw = 624e9, nv_bw = 360e9;
        const double total = double(ffn_bytes);
        const double share = (total/amd_bw - relay_ms(1, false)/1000.0)
                             / (total/amd_bw + total/nv_bw);
        if (share <= 0) return 0;
        return static_cast<uint32_t>(std::min(1.0, share)*blocks + 0.5);
    }
};

} // namespace strata::kfd::hetero
