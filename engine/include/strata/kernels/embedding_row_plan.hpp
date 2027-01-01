// Physical token-table contract. Resolve before upload, independently of LM-head encoding.
// The row plan describes source *wire bytes*; gather emits FP32 activations.
#pragma once
#include "strata/kernels/iq_format_contract.hpp"
#include "strata/kernels/f16_bits.hpp"

namespace strata::kernels {
enum class EmbeddingRowRoute : uint8_t { None, F32, F16, QuantBlock };
struct EmbeddingRowPlan {
    EmbeddingRowRoute route=EmbeddingRowRoute::None;
    size_t pitch=0;
    explicit constexpr operator bool() const noexcept {return route!=EmbeddingRowRoute::None;}
};
constexpr EmbeddingRowPlan resolve_embedding_rows(int type, uint64_t cols, uint64_t vocab, uint64_t bytes) noexcept {
    if (!vocab || !cols || cols>INT_MAX) return {};
    if ((type==0 && cols>SIZE_MAX/4) || (type==1 && cols>SIZE_MAX/2)) return {};
    const size_t pitch = type==0 ? size_t(cols)*4 : type==1 ? size_t(cols)*2 : iq_contract::row_bytes(type,int64_t(cols));
    if (!pitch || vocab > SIZE_MAX / pitch || bytes != pitch*vocab) return {};
    if (type==0 || type==1) return {type==0 ? EmbeddingRowRoute::F32 : EmbeddingRowRoute::F16,pitch};
    return iq_contract::embed_rows_grid(type,pitch,1,int64_t(cols))
        ? EmbeddingRowPlan{EmbeddingRowRoute::QuantBlock,pitch} : EmbeddingRowPlan{};
}
// A bytewise half load does not require a cast to an aligned SIMD or half object.
// GGUF is little-endian. Float rows come from aligned device wire images.
#if defined(__CUDACC__) || defined(__HIPCC__)
__host__ __device__
#endif
inline float typed_embedding_value(const uint8_t* row, size_t col, bool half) noexcept {
    if (half) {
        const auto* p=row+2*col;
        return f32_from_f16(uint16_t(p[0])|(uint16_t(p[1])<<8));
    }
    float value;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&value,row+4*col,4);
#else
    std::memcpy(&value,row+4*col,4);
#endif
    return value;
}
} // namespace strata::kernels
